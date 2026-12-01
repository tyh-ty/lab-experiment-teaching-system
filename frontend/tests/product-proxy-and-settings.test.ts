import assert from 'node:assert/strict';
import { test } from 'node:test';
import { NextRequest } from 'next/server';
import { POST as analyzePost } from '../src/app/api/analyze/route';
import { GET as customGet, POST as customPost } from '../src/app/api/experiments/custom/route';
import { DELETE as customDelete } from '../src/app/api/experiments/custom/[id]/route';

test('analyze route forwards validated confidenceThreshold and omits analysisConfig for preset experiments', async () => {
  const originalFetch = globalThis.fetch;
  const originalTimeout = globalThis.setTimeout;
  try {
    globalThis.setTimeout = ((callback: () => void) => {
      callback();
      return 0;
    }) as unknown as typeof setTimeout;

    // Invalid confidenceThreshold is rejected before contacting backend.
    const bad = await analyzePost(new NextRequest('http://localhost:3000/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        videoUrl: '/uploads/fixture.mp4',
        typeId: 'electricity',
        settings: { confidenceThreshold: 0.99 },
      }),
    }));
    assert.equal(bad.status, 400);

    let forwardedBody: Record<string, unknown> | null = null;
    globalThis.fetch = async (input, init) => {
      const url = String(input);
      if (url.endsWith('/api/analyze/experiment')) {
        forwardedBody = JSON.parse(String(init?.body || '{}'));
        return Response.json({ taskId: 'conf-test' });
      }
      return Response.json({ status: 'error', message: 'stop' });
    };

    const ok = await analyzePost(new NextRequest('http://localhost:3000/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        videoUrl: '/uploads/fixture.mp4',
        typeId: 'electricity',
        settings: { confidenceThreshold: 0.45 },
        analysisConfig: { handStrictness: 'strict' },
      }),
    }));
    await ok.text();
    assert.ok(forwardedBody);
    assert.deepEqual((forwardedBody as Record<string, unknown>).settings, { confidenceThreshold: 0.45 });
    assert.equal((forwardedBody as Record<string, unknown>).analysisConfig, undefined);
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalTimeout;
  }
});

test('custom experiments proxy issues HttpOnly session, strips client userId, and blocks cross-origin writes', async () => {
  const originalFetch = globalThis.fetch;
  try {
    let seenHeaders: Record<string, string> = {};
    let seenBody: Record<string, unknown> = {};
    globalThis.fetch = async (_input, init) => {
      seenHeaders = (init?.headers as Record<string, string>) || {};
      if (init?.body) seenBody = JSON.parse(String(init.body));
      return Response.json({ success: true, experiments: [] });
    };

    // GET sets HttpOnly session cookie and injects signed backend headers.
    const getRes = await customGet(new NextRequest('http://localhost:3000/api/experiments/custom?subject=physics'));
    assert.equal(getRes.status, 200);
    const cookie = getRes.cookies.get('lab_session');
    assert.ok(cookie?.value);
    assert.ok(seenHeaders['X-Lab-User-Id']);
    assert.ok(seenHeaders['X-Lab-Auth-Sig']);

    // POST strips spoofed userId from JSON body.
    const postRes = await customPost(new NextRequest('http://localhost:3000/api/experiments/custom', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        host: 'localhost:3000',
        origin: 'http://localhost:3000',
      },
      body: JSON.stringify({ userId: 'spoofed-victim', name: '测试', steps: [{ name: '一' }, { name: '二' }] }),
    }));
    assert.equal(postRes.status, 200);
    assert.equal('userId' in seenBody, false);

    // Cross-origin DELETE is rejected with 403.
    const csrfRes = await customDelete(
      new NextRequest('http://localhost:3000/api/experiments/custom/exp-1', {
        method: 'DELETE',
        headers: {
          host: 'localhost:3000',
          origin: 'https://evil.example',
        },
      }),
      { params: Promise.resolve({ id: 'exp-1' }) },
    );
    assert.equal(csrfRes.status, 403);

    // Missing Origin or protocol mismatch on DELETE is also rejected with 403.
    const missingOriginRes = await customDelete(
      new NextRequest('http://localhost:3000/api/experiments/custom/exp-1', {
        method: 'DELETE',
        headers: { host: 'localhost:3000' },
      }),
      { params: Promise.resolve({ id: 'exp-1' }) },
    );
    assert.equal(missingOriginRes.status, 403);

    const protoMismatchRes = await customDelete(
      new NextRequest('http://localhost:3000/api/experiments/custom/exp-1', {
        method: 'DELETE',
        headers: { host: 'localhost:3000', origin: 'https://localhost:3000' },
      }),
      { params: Promise.resolve({ id: 'exp-1' }) },
    );
    assert.equal(protoMismatchRes.status, 403);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('custom experiment with typeId and customSteps routes to generic analyzer with analysisConfig', async () => {
  const originalFetch = globalThis.fetch;
  const originalTimeout = globalThis.setTimeout;
  try {
    globalThis.setTimeout = ((callback: () => void) => {
      callback();
      return 0;
    }) as unknown as typeof setTimeout;

    let targetUrl = '';
    let sentBody: Record<string, unknown> = {};
    globalThis.fetch = async (input, init) => {
      const url = String(input);
      if (url.includes('/api/analyze/')) {
        if (!targetUrl) {
          targetUrl = url;
          sentBody = JSON.parse(String(init?.body || '{}'));
          return Response.json({ taskId: 'custom-generic-1' });
        }
      }
      return Response.json({ status: 'error', message: 'stop' });
    };

    const res = await analyzePost(new NextRequest('http://localhost:3000/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        videoUrl: '/uploads/fixture.mp4',
        typeId: 'custom',
        customSteps: [
          { name: '步骤一', actionType: 'operate' },
          { name: '步骤二', actionType: 'observe' },
        ],
        analysisConfig: { durationMin: 3, durationMax: 20, handStrictness: 'strict' },
      }),
    }));
    await res.text();
    assert.ok(targetUrl.endsWith('/api/analyze/semantic-keyframes'), `unexpected url: ${targetUrl}`);
    assert.deepEqual(sentBody.analysisConfig, { durationMin: 3, durationMax: 20, handStrictness: 'strict' });
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalTimeout;
  }
});
