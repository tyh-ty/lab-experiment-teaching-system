import { NextRequest } from 'next/server';

export const runtime = 'nodejs';
export const maxDuration = 300;

const BACKEND_URL = 'http://localhost:5001';

function sendSSE(controller: ReadableStreamDefaultController, event: string, data: unknown) {
  controller.enqueue(new TextEncoder().encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
}

export async function POST(request: NextRequest) {
  const body = await request.json();
  const { videoUrl, videoPath, typeId, customSteps, keySteps, analysisConfig } = body;

  // 判断分析模式：
  // 1. keySteps（预置实验步骤）→ 后端自动映射动作类型，通用分析器打分
  // 2. customSteps（自定义实验）→ 通用分析器
  // 3. 都没有 → 内置状态机（spring/parallelogram）
  let experiment = 'spring';
  if (keySteps && Array.isArray(keySteps) && keySteps.length >= 2) {
    experiment = 'key-steps';
  } else if (customSteps && Array.isArray(customSteps) && customSteps.length >= 2) {
    experiment = 'custom';
  } else if (typeId && typeof typeId === 'string') {
    const t = typeId.toLowerCase();
    if (t.includes('parallelogram')) experiment = 'parallelogram';
    else if (t.includes('hooke') || t.includes('spring')) experiment = 'spring';
  }

  // 路径解析
  let resolvedPath = videoPath;
  if (!resolvedPath && videoUrl) {
    const { resolve } = await import('path');
    resolvedPath = resolve(process.cwd(), 'public', videoUrl.replace(/^\//, ''));
    resolvedPath = resolvedPath.replace(/\\/g, '/');
  }

  if (!resolvedPath) {
    return new Response(JSON.stringify({ error: '缺少视频路径' }), {
      status: 400, headers: { 'Content-Type': 'application/json' }
    });
  }

  const stream = new ReadableStream({
    async start(controller) {
      try {
        // Step 1: 提交检测任务
        sendSSE(controller, 'status', { step: 'submitting', message: '正在提交分析任务...', progress: 5 });

        const submitRes = await fetch(`${BACKEND_URL}/api/analyze/semantic-keyframes`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            videoPath: resolvedPath,
            experiment,
            keySteps: experiment === 'key-steps' ? keySteps : undefined,
            customSteps: experiment === 'custom' ? customSteps : undefined,
            analysisConfig,
          }),
        });

        if (!submitRes.ok) {
          const err = await submitRes.json();
          sendSSE(controller, 'error', { message: err.error || '提交失败' });
          controller.close();
          return;
        }

        const { taskId } = await submitRes.json();
        sendSSE(controller, 'status', { step: 'processing', message: '模型已启动，正在检测关键帧...', progress: 10 });

        // Step 2: 轮询结果（最多480秒=8分钟，适应长视频）
        let lastProgress = 10;
        for (let i = 0; i < 240; i++) {
          await new Promise(r => setTimeout(r, 2000));

          const pollRes = await fetch(`${BACKEND_URL}/api/analyze/async/${taskId}`);
          const pollData = await pollRes.json();

          if (pollData.status === 'completed') {
            const result = pollData.result;
            sendSSE(controller, 'status', { step: 'done', message: '分析完成', progress: 100 });

            // 转换为前端期望的格式
            const keyframes = result.keyframes || [];
            const steps = result.steps || [];
            const dims = result.dimensionScores || null;
            const violations = result.violations || [];

            // 步骤分类规则：
            //   检测到 (score>0)      → 计入完整性
            //   完全未检测到 (score=0) → 未完成步骤
            //   issue 字段非空          → 发现的问题（时长合理不计入问题）
            const detectedSteps = steps.filter((s: any) => (s.score ?? 0) > 0);
            const correctSteps = steps.filter((s: any) => s.status === 'correct');
            const missingSteps = steps.filter((s: any) => (s.score ?? 0) === 0);
            const issueSteps = steps.filter((s: any) => s.issue);

            const report = {
              overallScore: result.overallScore || 70,
              // 完整性 = 检测到的步骤比例（关键动作都识别到即满分）
              completenessScore: Math.round(
                detectedSteps.length / Math.max(1, steps.length) * 100
              ),
              complianceScore: dims ? dims.normativity : (issueSteps.length === 0 ? 95 : 80),
              operationScore: dims ? dims.fluency : (result.cycleCount >= 2 ? 90 : 70),
              safetyScore: dims ? dims.precision : 90,
              recognizedActions: keyframes.map((kf: any) => ({
                time: `${kf.time}s`,
                action: kf.label || kf.state,
                status: ((kf.state === 'S3_LOADING' || kf.state === 'S4_SOLO_PULL') ? 'warning' : 'correct') as 'correct' | 'warning' | 'error',
                detail: `状态: ${kf.state}`,
              })),
              completedSteps: correctSteps.map((s: any) =>
                `${s.name} (${s.score}分${s.comment && !s.comment.startsWith('时长合理') ? ' - ' + s.comment : ''})`),
              missingSteps: missingSteps.map((s: any) => s.name),
              scoreDetails: steps.map((s: any) => ({
                name: s.name,
                score: s.score ?? 0,
                detail: s.scoreDetail || (s.issue ? `问题: ${s.issue}` : ''),
              })),
              issues: [
                ...issueSteps.map((s: any) =>
                  `${s.name} (${s.score}分): ${s.issue}`),
                ...violations.map((v: any) => `${v.name} (检测到${v.count}次)`),
              ],
              suggestions: dims ? [
                `动作质量5维评分: 规范性${dims.normativity} | 精度${dims.precision} | 角度${dims.angle_control} | 描点${dims.marking} | 流畅度${dims.fluency}`,
                '系统已完成自动检测，请人工复核关键帧标注和步骤评分',
              ] : ['系统已完成自动检测，请人工复核关键帧标注和步骤评分'],
              summary: result.summary || `检测到 ${result.keyframeCount} 个语义关键帧。`,
              rawSteps: steps,
            };

            sendSSE(controller, 'result', {
              report,
              emotionAnalysis: result.emotionAnalysis || null,
              safetyAnalysis: result.safetyAnalysis || null,
              steps,
            });
            sendSSE(controller, 'done', {});
            controller.close();
            return;
          }

          if (pollData.status === 'error') {
            sendSSE(controller, 'error', { message: pollData.message || '分析失败' });
            controller.close();
            return;
          }

          // 进度推送
          const progress = 10 + Math.floor((pollData.progress || 0) * 0.9);
          if (progress > lastProgress) {
            lastProgress = progress;
            sendSSE(controller, 'status', {
              step: 'processing',
              message: pollData.message || '检测中...',
              progress,
            });
          }
        }

        // 超时
        sendSSE(controller, 'error', { message: '分析超时，请重试' });
        controller.close();

      } catch (error) {
        console.error('[analyze] Error:', error);
        sendSSE(controller, 'error', {
          message: error instanceof Error ? error.message : '分析失败'
        });
        controller.close();
      }
    }
  });

  return new Response(stream, {
    headers: {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
    },
  });
}
