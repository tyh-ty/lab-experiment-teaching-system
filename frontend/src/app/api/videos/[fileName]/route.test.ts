import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdir, writeFile, unlink } from 'node:fs/promises';
import path from 'node:path';
import { test } from 'node:test';
import { NextRequest } from 'next/server';
import { GET, HEAD } from './route';

test('new uploads are immediately readable and support browser byte ranges', async () => {
  const fileName = `video-route-test-${randomUUID()}.mp4`;
  const directory = path.resolve(process.cwd(), 'public/uploads');
  const file = path.join(directory, fileName);
  await mkdir(directory, { recursive: true });
  await writeFile(file, Buffer.from('0123456789'));
  const context = { params: Promise.resolve({ fileName }) };
  try {
    const response = await GET(new NextRequest('http://localhost/api/videos/test', { headers: { range: 'bytes=2-5' } }), context);
    assert.equal(response.status, 206);
    assert.equal(response.headers.get('content-range'), 'bytes 2-5/10');
    assert.equal(await response.text(), '2345');
    const head = await HEAD(new NextRequest('http://localhost/api/videos/test'), context);
    assert.equal(head.headers.get('content-length'), '10');
    assert.equal(await head.text(), '');
    const suffix = await GET(new NextRequest('http://localhost/api/videos/test', { headers: { range: 'bytes=-3' } }), context);
    assert.equal(await suffix.text(), '789');
    const invalid = await GET(new NextRequest('http://localhost/api/videos/test', { headers: { range: 'bytes=20-30' } }), context);
    assert.equal(invalid.status, 416);
  } finally { await unlink(file); }
});

test('video serving rejects traversal and missing files', async () => {
  const request = new NextRequest('http://localhost/api/videos/test');
  assert.equal((await GET(request, { params: Promise.resolve({ fileName: '../package.json' }) })).status, 400);
  assert.equal((await GET(request, { params: Promise.resolve({ fileName: 'missing-video-test.mp4' }) })).status, 404);
});
