import assert from 'node:assert/strict';
import { test } from 'node:test';
import { NextRequest } from 'next/server';
import { POST } from './route';

test('upload analysis calls the semantic action pipeline and carries actual action evidence', async () => {
  const originalFetch = globalThis.fetch;
  let submittedUrl = '', submittedBody: Record<string, unknown> = {};
  globalThis.fetch = async (input, options) => {
    const url = String(input);
    if (url.includes('/async/')) {
      return Response.json({ status: 'completed', result: {
        overallScore: 0, scoringStatus: 'provisional', steps: [],
        actionSegments: [{ id: 'a1', actionId: 'record', label: '记录数据', start: 1, end: 2, confidence: .9 }],
      } });
    }
    submittedUrl = url;
    submittedBody = JSON.parse(String(options?.body)) as Record<string, unknown>;
    return Response.json({ taskId: 'test-task' }, { status: 202 });
  };
  try {
    const response = await POST(new NextRequest('http://localhost/api/analyze', {
      method: 'POST', body: JSON.stringify({ videoUrl: '/api/videos/clip.mp4', typeId: 'mechanics' }),
    }));
    const output = await response.text();
    assert.ok(submittedUrl.endsWith('/api/analyze/action-steps'));
    assert.equal(submittedBody.typeId, 'mechanics');
    assert.ok(output.includes('"overallScore":0'));
    assert.ok(output.includes('记录数据'));
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('malformed JSON returns a usable validation response', async () => {
  const response = await POST(new NextRequest('http://localhost/api/analyze', {
    method: 'POST', body: '{',
  }));
  assert.equal(response.status, 400);
});
