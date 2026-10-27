import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { extname, resolve } from 'node:path';
import { Readable } from 'node:stream';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
type Context = { params: Promise<{ fileName: string }> };
const TYPES: Record<string, string> = {
  '.mp4': 'video/mp4', '.webm': 'video/webm', '.mov': 'video/quicktime',
  '.avi': 'video/x-msvideo', '.mkv': 'video/x-matroska',
};

function byteRange(value: string, size: number): [number, number] | null {
  const match = /^bytes=(\d*)-(\d*)$/i.exec(value);
  if (!match || (!match[1] && !match[2]) || size === 0) return null;
  if (!match[1]) {
    const count = Number(match[2]);
    return Number.isSafeInteger(count) && count > 0 ? [Math.max(0, size - count), size - 1] : null;
  }
  const start = Number(match[1]);
  const requestedEnd = match[2] ? Number(match[2]) : size - 1;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(requestedEnd)
      || start >= size || requestedEnd < start) return null;
  return [start, Math.min(requestedEnd, size - 1)];
}

async function video(request: Request, context: Context, head: boolean) {
  const { fileName } = await context.params;
  const contentType = TYPES[extname(fileName).toLowerCase()];
  if (!/^[\w.\-]+$/.test(fileName) || !contentType) {
    return Response.json({ error: '视频名称无效' }, { status: 400 });
  }
  const path = resolve(process.cwd(), 'public', 'uploads', fileName);
  try {
    const file = await stat(path);
    if (!file.isFile()) return Response.json({ error: '视频不存在' }, { status: 404 });
    const headers = new Headers({ 'Content-Type': contentType, 'Accept-Ranges': 'bytes',
      'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff' });
    const rangeHeader = head ? null : request.headers.get('Range');
    const range = rangeHeader ? byteRange(rangeHeader, file.size) : null;
    if (rangeHeader && !range) {
      headers.set('Content-Range', `bytes */${file.size}`);
      return new Response(null, { status: 416, headers });
    }
    const [start, end] = range ?? [0, file.size - 1];
    headers.set('Content-Length', String(head || file.size === 0 ? file.size : end - start + 1));
    if (range) headers.set('Content-Range', `bytes ${start}-${end}/${file.size}`);
    const stream = head || file.size === 0 ? null : Readable.toWeb(createReadStream(path, { start, end })) as ReadableStream;
    return new Response(stream, { status: range ? 206 : 200, headers });
  } catch (error) {
    if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') {
      return Response.json({ error: '视频不存在' }, { status: 404 });
    }
    console.error('[uploaded-video] Read failed:', error);
    return Response.json({ error: '视频读取失败' }, { status: 500 });
  }
}

export const GET = (request: Request, context: Context) => video(request, context, false);
export const HEAD = (request: Request, context: Context) => video(request, context, true);
