import assert from 'node:assert/strict';
import { test } from 'node:test';
import { mkdtemp, mkdir, writeFile, unlink, rmdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

test('runtime uploads stream full, bounded and suffix ranges without loading the whole video', async () => {
  const { GET, HEAD } = await import('../src/app/api/uploaded-videos/[fileName]/route');
  const cwd = process.cwd();
  const directory = await mkdtemp(join(tmpdir(), 'experiment-video-'));
  await mkdir(join(directory, 'public', 'uploads'), { recursive: true });
  const file = join(directory, 'public', 'uploads', 'sample.webm');
  await writeFile(file, Buffer.from('0123456789'));
  const context = { params: Promise.resolve({ fileName: 'sample.webm' }) };
  try {
    process.chdir(directory);
    const full = await GET(new Request('http://localhost/video'), context);
    assert.equal(full.status, 200);
    assert.equal(full.headers.get('Content-Type'), 'video/webm');
    assert.equal(await full.text(), '0123456789');
    for (const [range, text, contentRange] of [
      ['bytes=2-4', '234', 'bytes 2-4/10'],
      ['bytes=-3', '789', 'bytes 7-9/10'],
      ['bytes=8-', '89', 'bytes 8-9/10'],
    ]) {
      const response = await GET(new Request('http://localhost/video', { headers: { Range: range } }), context);
      assert.equal(response.status, 206);
      assert.equal(response.headers.get('Content-Range'), contentRange);
      assert.equal(await response.text(), text);
    }
    for (const range of ['bytes=20-', 'bytes=8-2', 'bytes=-0', 'bytes=0-1,4-5']) {
      const invalid = await GET(new Request('http://localhost/video', { headers: { Range: range } }), context);
      assert.equal(invalid.status, 416);
    }
    const head = await HEAD(new Request('http://localhost/video'), context);
    assert.equal(head.headers.get('Content-Length'), '10');
    assert.equal(await head.text(), '');
    assert.equal((await GET(new Request('http://localhost/video'), { params: Promise.resolve({ fileName: '../outside.webm' }) })).status, 400);
    assert.equal((await GET(new Request('http://localhost/video'), { params: Promise.resolve({ fileName: 'missing.webm' }) })).status, 404);
  } finally {
    process.chdir(cwd);
    await unlink(file);
    await rmdir(join(directory, 'public', 'uploads'));
    await rmdir(join(directory, 'public'));
    await rmdir(directory);
  }
});
