import { NextRequest } from 'next/server';
import { isAbsolute, relative, resolve } from 'node:path';
import { experimentReport, type ExperimentEvaluation } from '../../../lib/experiment-evaluation';
import { SUBJECT_CONFIGS } from '../../../lib/experiment-config';

export const runtime = 'nodejs';
export const maxDuration = 1800;

const BACKEND_URL = 'http://localhost:5001';

interface LegacyStep {
  name: string; score?: number | null; status?: string; issue?: string;
  comment?: string; scoreDetail?: string;
}
interface LegacyKeyframe { time: number; label?: string; state?: string }
interface BackendResult {
  experimentEvaluation?: ExperimentEvaluation; reviewRevision?: number;
  keyframes?: LegacyKeyframe[]; steps?: LegacyStep[];
  dimensionScores?: { normativity: number; precision: number; fluency: number; angle_control: number; marking: number };
  violations?: { name: string; count: number }[];
  overallScore?: number | null; cycleCount?: number; keyframeCount?: number; summary?: string;
  emotionAnalysis?: unknown; safetyAnalysis?: unknown;
}

function sendSSE(controller: ReadableStreamDefaultController, event: string, data: unknown) {
  controller.enqueue(new TextEncoder().encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
}

export async function POST(request: NextRequest) {
  let body: Record<string, unknown>;
  try {
    const value: unknown = await request.json();
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('请求格式无效');
    body = value as Record<string, unknown>;
  } catch {
    return Response.json({ error: '请求必须为 JSON 对象' }, { status: 400 });
  }
  const { videoUrl, videoPath, typeId, customSteps, keySteps, analysisConfig } = body;
  const selectedExperiment = typeof typeId === 'string' && typeId.length > 0;
  const preset = Object.values(SUBJECT_CONFIGS).flatMap((subject) => subject.types).find((item) => item.id === typeId);

  // 以下模式仅用于兼容没有 typeId 的历史请求；页面请求按实验评分表处理。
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
  let resolvedPath = typeof videoPath === 'string' ? videoPath : undefined;
  if (!resolvedPath && videoUrl) {
    if (typeof videoUrl !== 'string' || !/^\/uploads\/[^/\\]+$/.test(videoUrl)) {
      return Response.json({ error: '请选择已上传的视频' }, { status: 400 });
    }
    resolvedPath = resolve(process.cwd(), 'public', videoUrl.slice(1));
  }

  if (!resolvedPath) {
    return new Response(JSON.stringify({ error: '缺少视频路径' }), {
      status: 400, headers: { 'Content-Type': 'application/json' }
    });
  }
  const uploadRoot = resolve(process.cwd(), 'public', 'uploads');
  const inside = relative(uploadRoot, resolve(resolvedPath));
  if (!inside || inside.startsWith('..') || isAbsolute(inside)) {
    return Response.json({ error: '视频路径超出上传目录' }, { status: 400 });
  }
  resolvedPath = resolve(resolvedPath).replace(/\\/g, '/');

  const stream = new ReadableStream({
    async start(controller) {
      try {
        // Step 1: 提交检测任务
        sendSSE(controller, 'status', { step: 'submitting', message: '正在提交分析任务...', progress: 5 });

        const submitRes = await fetch(`${BACKEND_URL}/api/analyze/${selectedExperiment ? 'experiment' : 'semantic-keyframes'}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            videoPath: resolvedPath,
            typeId,
            experimentName: preset?.name || body.customExperimentName,
            experiment,
            keySteps: selectedExperiment ? (preset?.keySteps || keySteps) : experiment === 'key-steps' ? keySteps : undefined,
            customSteps: selectedExperiment ? customSteps : experiment === 'custom' ? customSteps : undefined,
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
        sendSSE(controller, 'status', { step: 'processing', taskId, message: '正在按所选实验准备步骤评价...', progress: 10 });

        // Step 2: 轮询结果（最多480秒=8分钟，适应长视频）
        let lastProgress = 10;
        for (let i = 0; i < (selectedExperiment ? 850 : 240); i++) {
          await new Promise(r => setTimeout(r, 2000));

          const pollRes = await fetch(`${BACKEND_URL}/api/analyze/async/${taskId}`);
          if (!pollRes.ok) throw new Error(`任务查询失败（${pollRes.status}），任务编号 ${taskId}`);
          const pollData = await pollRes.json() as { status: string; result?: BackendResult; progress?: number; message?: string };

          if (pollData.status === 'completed') {
            const result = pollData.result;
            if (!result) throw new Error('已完成任务缺少结果');
            if (result.experimentEvaluation?.rubricStatus === 'draft_requires_teacher_confirmation') {
              throw new Error('后端仍在使用旧版人工评分流程，请重启后端后使用模型重新评分');
            }
            sendSSE(controller, 'status', { step: 'done', message: '分析完成', progress: 100 });
            if (result.experimentEvaluation) {
              sendSSE(controller, 'result', {
                taskId, evaluation: result.experimentEvaluation, reviewRevision: result.reviewRevision ?? 0,
                report: experimentReport(result.experimentEvaluation), steps: [],
                emotionAnalysis: result.emotionAnalysis ?? null, safetyAnalysis: result.safetyAnalysis ?? null,
              });
              sendSSE(controller, 'done', {});
              controller.close();
              return;
            }
            if (selectedExperiment) throw new Error('实验评价结果格式不匹配，请检查后端版本');

            // 转换为前端期望的格式
            const keyframes = result.keyframes || [];
            const steps = result.steps || [];
            const dims = result.dimensionScores || null;
            const violations = result.violations || [];

            // 步骤分类规则：
            //   检测到 (score>0)      → 计入完整性
            //   完全未检测到 (score=0) → 未完成步骤
            //   issue 字段非空          → 发现的问题（时长合理不计入问题）
            const detectedSteps = steps.filter((s) => (s.score ?? 0) > 0);
            const correctSteps = steps.filter((s) => s.status === 'correct');
            const missingSteps = steps.filter((s) => (s.score ?? 0) === 0);
            const issueSteps = steps.filter((s) => s.issue);

            const report = {
              overallScore: result.overallScore ?? 70,
              // 完整性 = 检测到的步骤比例（关键动作都识别到即满分）
              completenessScore: Math.round(
                detectedSteps.length / Math.max(1, steps.length) * 100
              ),
              complianceScore: dims ? dims.normativity : (issueSteps.length === 0 ? 95 : 80),
              operationScore: dims ? dims.fluency : ((result.cycleCount ?? 0) >= 2 ? 90 : 70),
              safetyScore: dims ? dims.precision : 90,
              recognizedActions: keyframes.map((kf) => ({
                time: `${kf.time}s`,
                action: kf.label || kf.state,
                status: ((kf.state === 'S3_LOADING' || kf.state === 'S4_SOLO_PULL') ? 'warning' : 'correct') as 'correct' | 'warning' | 'error',
                detail: `状态: ${kf.state}`,
              })),
              completedSteps: correctSteps.map((s) =>
                `${s.name} (${s.score}分${s.comment && !s.comment.startsWith('时长合理') ? ' - ' + s.comment : ''})`),
              missingSteps: missingSteps.map((s) => s.name),
              scoreDetails: steps.map((s) => ({
                name: s.name,
                score: s.score ?? 0,
                detail: s.scoreDetail || (s.issue ? `问题: ${s.issue}` : ''),
              })),
              issues: [
                ...issueSteps.map((s) =>
                  `${s.name} (${s.score}分): ${s.issue}`),
                ...violations.map((v) => `${v.name} (检测到${v.count}次)`),
              ],
              suggestions: dims ? [
                `动作质量5维评分: 规范性${dims.normativity} | 精度${dims.precision} | 角度${dims.angle_control} | 描点${dims.marking} | 流畅度${dims.fluency}`,
                '系统已完成自动检测，请人工复核关键帧标注和步骤评分',
              ] : ['系统已完成自动检测，请人工复核关键帧标注和步骤评分'],
              summary: result.summary || `检测到 ${result.keyframeCount} 个语义关键帧。`,
            };

            sendSSE(controller, 'result', {
              report,
              emotionAnalysis: result.emotionAnalysis || null,
              safetyAnalysis: result.safetyAnalysis || null,
              steps: result.steps || [],
            });
            sendSSE(controller, 'done', {});
            controller.close();
            return;
          }

          if (pollData.status === 'error' || pollData.status === 'interrupted') {
            sendSSE(controller, 'error', { message: pollData.message || (pollData.status === 'interrupted' ? '服务已重启，任务中断，请重试' : '分析失败') });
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
