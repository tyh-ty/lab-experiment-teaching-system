import { NextRequest } from 'next/server';
import path from 'node:path';
import { createAnalysisReport } from '@/lib/analysis-report';

export const runtime = 'nodejs';
export const maxDuration = 1800;
const BACKEND_URL = 'http://127.0.0.1:5001';

function asRecord(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown> : {};
}

export async function GET() {
  try {
    const response = await fetch(`${BACKEND_URL}/api/actions/capabilities`, {
      signal: AbortSignal.timeout(5000), cache: 'no-store',
    });
    return Response.json(await response.json(), { status: response.status });
  } catch {
    return Response.json({ error: '无法连接动作分析后端', experiments: [] }, { status: 503 });
  }
}

export async function POST(request: NextRequest) {
  let body: Record<string, unknown>;
  try {
    body = asRecord(await request.json());
  } catch {
    return Response.json({ error: '请求必须为有效 JSON' }, { status: 400 });
  }
  const { typeId, videoUrl, videoPath, keySteps, customSteps } = body;
  const uploads = path.resolve(process.cwd(), 'public', 'uploads');
  let resolvedPath = typeof videoPath === 'string' ? path.resolve(videoPath) : '';
  if (!resolvedPath && typeof videoUrl === 'string' && videoUrl.startsWith('/uploads/')) {
    resolvedPath = path.resolve(process.cwd(), 'public', videoUrl.slice(1));
  }
  if (!resolvedPath && typeof videoUrl === 'string' && videoUrl.startsWith('/api/videos/')) {
    resolvedPath = path.resolve(uploads, videoUrl.slice('/api/videos/'.length));
  }
  const relative = path.relative(uploads, resolvedPath);
  if (!resolvedPath || relative.startsWith('..') || path.isAbsolute(relative) || typeof typeId !== 'string') {
    return Response.json({ error: '请提供上传目录中的视频和实验类型' }, { status: 400 });
  }

  let active = true;
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: string, data: unknown) => {
        if (active) controller.enqueue(new TextEncoder().encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
      };
      try {
        send('status', { progress: 1, message: '正在提交语义动作识别任务...' });
        const submit = await fetch(`${BACKEND_URL}/api/analyze/action-steps`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ videoPath: resolvedPath, typeId, keySteps, customSteps }),
          signal: request.signal,
        });
        const submitted = asRecord(await submit.json());
        if (!submit.ok || typeof submitted.taskId !== 'string') {
          throw new Error(typeof submitted.error === 'string' ? submitted.error : '分析任务提交失败');
        }
        send('status', { progress: 2, message: '开始识别视频中的实际动作...', taskId: submitted.taskId });
        for (let attempt = 0; attempt < 900 && active && !request.signal.aborted; attempt++) {
          const response = await fetch(`${BACKEND_URL}/api/analyze/async/${submitted.taskId}`, {
            signal: request.signal, cache: 'no-store',
          });
          if (!response.ok) throw new Error('读取分析任务失败');
          const task = asRecord(await response.json());
          if (task.status === 'completed') {
            const result = asRecord(task.result);
            send('status', { progress: 100, message: '动作识别、步骤聚合与评分完成' });
            send('result', {
              report: createAnalysisReport(result), steps: result.steps ?? [],
              emotionAnalysis: result.emotionAnalysis ?? null, safetyAnalysis: result.safetyAnalysis ?? null,
            });
            send('done', {});
            return;
          }
          if (task.status === 'error') throw new Error(typeof task.message === 'string' ? task.message : '分析失败');
          send('status', { progress: task.progress ?? 2, message: task.message ?? '动作分析中...' });
          await new Promise<void>(resolve => setTimeout(resolve, 2000));
        }
        if (active && !request.signal.aborted) throw new Error('分析等待超时，任务结果仍保存在后端');
      } catch (error: unknown) {
        if (!request.signal.aborted) send('error', { message: error instanceof Error ? error.message : '分析失败' });
      } finally {
        if (active) { active = false; controller.close(); }
      }
    },
    cancel() { active = false; },
  });
  return new Response(stream, { headers: {
    'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache, no-transform', Connection: 'keep-alive',
  } });
}
