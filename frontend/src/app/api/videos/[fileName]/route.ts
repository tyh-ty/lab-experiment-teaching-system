import { createReadStream } from 'node:fs';
import { realpath, stat } from 'node:fs/promises';
import path from 'node:path';
import { Readable } from 'node:stream';
import { NextRequest } from 'next/server';

export const runtime = 'nodejs';
interface Context { params: Promise<{ fileName: string }> }

async function serve(request: NextRequest, context: Context, head: boolean) {
  const { fileName } = await context.params;
  if (!/^[A-Za-z0-9][A-Za-z0-9_.-]*\.(mp4|webm|mov|avi|mkv|m4v)$/i.test(fileName)) {
    return Response.json({ error: '无效的视频文件名' }, { status: 400 });
  }
  const directory = path.resolve(process.cwd(), 'public/uploads');
  try {
    const file = await realpath(path.join(directory, fileName));
    const relative = path.relative(directory, file);
    if (relative.startsWith('..') || path.isAbsolute(relative)) return new Response(null, { status: 400 });
    const info = await stat(file);
    if (!info.isFile()) return new Response(null, { status: 404 });
    const contentTypes: Record<string, string> = {
      '.mp4': 'video/mp4', '.m4v': 'video/mp4', '.webm': 'video/webm',
      '.mov': 'video/quicktime', '.avi': 'video/x-msvideo', '.mkv': 'video/x-matroska',
    };
    const headers = new Headers({
      'Content-Type': contentTypes[path.extname(fileName).toLowerCase()],
      'Accept-Ranges': 'bytes', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
    });
    let start = 0, end = info.size - 1, status = 200;
    const range = request.headers.get('range');
    if (range) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(range);
      if (!match || (!match[1] && !match[2])) return new Response(null, { status: 416, headers: { 'Content-Range': `bytes */${info.size}` } });
      if (!match[1]) {
        const suffix = Number(match[2]);
        start = suffix > 0 ? Math.max(0, info.size - suffix) : info.size;
      } else {
        start = Number(match[1]);
        if (match[2]) end = Math.min(Number(match[2]), end);
      }
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start >= info.size || start > end) {
        return new Response(null, { status: 416, headers: { 'Content-Range': `bytes */${info.size}` } });
      }
      status = 206;
      headers.set('Content-Range', `bytes ${start}-${end}/${info.size}`);
    }
    headers.set('Content-Length', String(info.size === 0 ? 0 : end - start + 1));
    if (head || info.size === 0) return new Response(null, { status, headers });
    const stream = Readable.toWeb(createReadStream(file, { start, end })) as ReadableStream<Uint8Array>;
    return new Response(stream, { status, headers });
  } catch (error: unknown) {
    const missing = error instanceof Error && 'code' in error && error.code === 'ENOENT';
    return Response.json({ error: missing ? '视频不存在' : '无法读取视频' }, { status: missing ? 404 : 500 });
  }
}

export async function GET(request: NextRequest, context: Context) { return serve(request, context, false); }
export async function HEAD(request: NextRequest, context: Context) { return serve(request, context, true); }
