import assert from 'node:assert/strict';
import { test } from 'node:test';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, resolve } from 'node:path';
import { NextRequest } from 'next/server';
import { POST as analyzePOST } from '../src/app/api/analyze/route';
import { POST } from '../src/app/api/upload/route';
import { VIDEO_EXTENSIONS, ignoreStrayFileDrag, videoFileError } from '../src/lib/video-upload';

function upload(name: string, type: string) {
  const form = new FormData();
  form.append('video', new File(['content'], name, { type }));
  return POST(new NextRequest('http://localhost/api/upload', { method: 'POST', body: form }));
}

test('accepts the video formats the backend analyzes, in any letter case', () => {
  for (const name of ['a.mp4', 'a.webm', 'a.mov', 'a.avi', 'a.mkv', 'A.MP4', 'cover.jpg.mp4']) {
    assert.equal(videoFileError(name), null, name);
  }
});

test('rejects images, unsupported videos and names without a format, naming the chosen file', () => {
  for (const name of ['2228753ad.jpg', 'clip.mp4.jpg', 'clip.wmv', 'clip', 'mp4', '.']) {
    assert.match(videoFileError(name) ?? '', new RegExp(`「${name.replace('.', '\\.')}」`), name);
  }
});

test('frontend formats match the list the backend accepts', async () => {
  const backend = await readFile(join(process.cwd(), '..', 'backend', 'experiment_api.py'), 'utf8');
  const match = /suffix\.lower\(\) not in \{([^}]+)\}/.exec(backend);
  assert.ok(match, 'backend format list not found');
  const backendFormats = match[1].split(',').map((item) => item.trim().replace(/"/g, ''));
  assert.deepEqual([...VIDEO_EXTENSIONS].sort(), backendFormats.sort());
});

test('a file dropped outside the box is held back, handled and non-file drags are left alone', () => {
  const drag = (types: string[], defaultPrevented = false) => {
    let prevented = false;
    const dataTransfer = { types, dropEffect: 'copy' };
    ignoreStrayFileDrag({ defaultPrevented, dataTransfer, preventDefault: () => { prevented = true; } } as unknown as DragEvent);
    return { prevented, effect: dataTransfer.dropEffect };
  };
  assert.deepEqual(drag(['Files']), { prevented: true, effect: 'none' });
  assert.deepEqual(drag(['Files'], true), { prevented: false, effect: 'copy' });
  assert.deepEqual(drag(['text/plain']), { prevented: false, effect: 'copy' });
});

test('upload route refuses an image before writing anything and stores a video only in public/uploads', async () => {
  const cwd = process.cwd();
  const directory = await mkdtemp(join(tmpdir(), 'experiment-upload-'));
  const prevBackendDir = process.env.BACKEND_UPLOAD_DIR;
  const prevUploadDir = process.env.UPLOAD_DIR;
  try {
    process.chdir(directory);
    delete process.env.BACKEND_UPLOAD_DIR;
    delete process.env.UPLOAD_DIR;

    const refused = await upload('cover.jpg', 'image/jpeg');
    assert.equal(refused.status, 400);
    assert.match((await refused.json()).error, /「cover\.jpg」/);
    assert.equal(existsSync(join(directory, 'public')), false);

    const stored = await upload('clip.mp4', 'video/mp4');
    assert.equal(stored.status, 200);
    const payload = await stored.json();
    assert.equal(payload.success, true);

    const files = await readdir(join(directory, 'public', 'uploads'));
    assert.equal(files.length, 1);
    assert.match(files[0], /_clip\.mp4$/);
    assert.equal(payload.videoUrl, `/uploads/${files[0]}`);
    assert.equal(payload.videoPath, `public/uploads/${files[0]}`);
    assert.equal(existsSync(resolve(payload.videoPath)), true);
  } finally {
    if (prevBackendDir === undefined) delete process.env.BACKEND_UPLOAD_DIR;
    else process.env.BACKEND_UPLOAD_DIR = prevBackendDir;
    if (prevUploadDir === undefined) delete process.env.UPLOAD_DIR;
    else process.env.UPLOAD_DIR = prevUploadDir;
    process.chdir(cwd);
    await rm(directory, { recursive: true, force: true });
  }
});

test('upload route without BACKEND_UPLOAD_DIR avoids hardcoded E: paths and passes /api/analyze root validation', async () => {
  const cwd = process.cwd();
  const directory = await mkdtemp(join(tmpdir(), 'experiment-upload-contract-'));
  const prevBackendDir = process.env.BACKEND_UPLOAD_DIR;
  const prevUploadDir = process.env.UPLOAD_DIR;
  const originalFetch = globalThis.fetch;
  try {
    process.chdir(directory);
    delete process.env.BACKEND_UPLOAD_DIR;
    delete process.env.UPLOAD_DIR;

    const stored = await upload('demo.mp4', 'video/mp4');
    assert.equal(stored.status, 200);
    const payload = await stored.json();

    assert.doesNotMatch(payload.videoPath, /^[A-Za-z]:/);
    assert.equal(isAbsolute(payload.videoPath), false);

    const savedFile = resolve(payload.videoPath);
    const uploadRoot = resolve(process.cwd(), 'public', 'uploads');
    const inside = relative(uploadRoot, savedFile);
    assert.equal(existsSync(savedFile), true);
    assert.ok(inside && !inside.startsWith('..') && !isAbsolute(inside));

    let forwardedPath: string | undefined;
    globalThis.fetch = async (_input, init) => {
      const body = JSON.parse(String(init?.body ?? '{}'));
      forwardedPath = body.videoPath;
      return Response.json({ error: 'stop after validation' }, { status: 400 });
    };

    const analyzeResponse = await analyzePOST(new NextRequest('http://localhost/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ videoPath: payload.videoPath }),
    }));
    assert.equal(analyzeResponse.status, 200);
    await analyzeResponse.text();
    assert.equal(forwardedPath, savedFile.replace(/\\/g, '/'));
  } finally {
    globalThis.fetch = originalFetch;
    if (prevBackendDir === undefined) delete process.env.BACKEND_UPLOAD_DIR;
    else process.env.BACKEND_UPLOAD_DIR = prevBackendDir;
    if (prevUploadDir === undefined) delete process.env.UPLOAD_DIR;
    else process.env.UPLOAD_DIR = prevUploadDir;
    process.chdir(cwd);
    await rm(directory, { recursive: true, force: true });
  }
});
