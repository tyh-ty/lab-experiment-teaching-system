import { NextRequest } from 'next/server';

export const runtime = 'nodejs';
type Context = { params: Promise<{ taskId: string }> };

async function proxy(request: NextRequest, context: Context, review: boolean) {
  const { taskId } = await context.params;
  if (!/^[a-f0-9]{32}$/.test(taskId)) return Response.json({ error: '任务编号无效' }, { status: 400 });
  try {
    const response = await fetch(`http://127.0.0.1:5001/api/analyze/experiment/${taskId}${review ? '/review' : ''}`, {
      method: review ? 'POST' : 'GET',
      headers: { 'Content-Type': 'application/json' },
      body: review ? JSON.stringify(await request.json()) : undefined,
      cache: 'no-store', signal: AbortSignal.timeout(15000),
    });
    return Response.json(await response.json(), { status: response.status });
  } catch (error) {
    return Response.json({ error: error instanceof Error ? error.message : '任务服务不可用' }, { status: 502 });
  }
}

export const GET = (request: NextRequest, context: Context) => proxy(request, context, false);
export const POST = (request: NextRequest, context: Context) => proxy(request, context, true);
