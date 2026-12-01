import assert from 'node:assert/strict';
import { test } from 'node:test';
import { NextRequest } from 'next/server';
import { POST } from '../src/app/api/analyze/route';

test('SSE report preserves numeric scores and keeps missing scores null for review', async () => {
  const originalFetch = globalThis.fetch;
  const originalTimeout = globalThis.setTimeout;
  try {
    // Skip polling delays; all backend responses are local test fixtures.
    globalThis.setTimeout = ((callback: () => void) => {
      callback();
      return 0;
    }) as unknown as typeof setTimeout;

    for (const [score, expected] of [[0, 0], [null, null], [undefined, null], [83.5, 83.5]] as const) {
      globalThis.fetch = async (input) => {
        const url = String(input);
        return Response.json(url.endsWith('/semantic-keyframes')
          ? { taskId: 'score-test' }
          : { status: 'completed', result: {
            overallScore: score,
            steps: [{ name: '未完成', score: 0 }],
            dimensionScores: { normativity: 0, fluency: 0, precision: 0 },
          } });
      };
      const response = await POST(new NextRequest('http://localhost/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          videoUrl: '/uploads/fixture.mp4',
          keySteps: ['步骤1', '步骤2'],
        }),
      }));
      const events = (await response.text()).split('\n\n');
      const resultEvent = events.find((event) => event.startsWith('event: result\n'));
      assert.ok(resultEvent, 'completed task emits result event');
      const { report } = JSON.parse(resultEvent.split('\ndata: ')[1]);
      assert.equal(report.overallScore, expected, `input score: ${score}`);
      assert.equal(report.requiresReview, expected === null);
      if (expected === null) {
        assert.match(report.summary, /待复核/);
      }
      assert.equal(report.complianceScore, 0);
      assert.equal(report.operationScore, 0);
      assert.equal(report.safetyScore, 0);
      assert.equal(report.scoreDetails[0].score, 0);
      assert.ok(events.some((event) => event.startsWith('event: done\n')));
    }
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalTimeout;
  }
});

test('analyze route rejects requests missing typeId, keySteps, and customSteps with 400', async () => {
  for (const payload of [
    { videoUrl: '/uploads/fixture.mp4' },
    { videoUrl: '/uploads/fixture.mp4', typeId: '   ', keySteps: [], customSteps: [] },
    { videoUrl: '/uploads/fixture.mp4', keySteps: ['仅一步'] },
  ]) {
    const response = await POST(new NextRequest('http://localhost/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }));
    assert.equal(response.status, 400);
    const body = await response.json();
    assert.match(body.error, /实验类型/);
  }
});

test('missing or corrupt result JSON errors immediately stop SSE polling', async () => {
  const originalFetch = globalThis.fetch;
  const originalTimeout = globalThis.setTimeout;
  try {
    globalThis.setTimeout = ((callback: () => void) => {
      callback();
      return 0;
    }) as unknown as typeof setTimeout;
    for (const typeId of [undefined, 'hydra_acid']) {
      let calls = 0;
      globalThis.fetch = async () => {
        calls++;
        return Response.json(calls === 1
          ? { taskId: 'damaged-result' }
          : { status: 'error', message: '结果文件丢失或损坏', result: null });
      };
      const response = await POST(new NextRequest('http://localhost/api/analyze', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(typeId
          ? { videoUrl: '/uploads/fixture.mp4', typeId }
          : { videoUrl: '/uploads/fixture.mp4', keySteps: ['步骤1', '步骤2'] }),
      }));
      const events = (await response.text()).split('\n\n');
      const errorEvent = events.find((event) => event.startsWith('event: error\n'));
      assert.ok(errorEvent);
      assert.equal(JSON.parse(errorEvent.split('\ndata: ')[1]).message, '结果文件丢失或损坏');
      assert.equal(calls, 2);
      assert.ok(!events.some((event) => event.startsWith('event: result\n')));
    }
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalTimeout;
  }
});

test('interrupted task emits a retry error and stops polling', async () => {
  const originalFetch = globalThis.fetch;
  const originalTimeout = globalThis.setTimeout;
  try {
    globalThis.setTimeout = ((callback: () => void) => {
      callback();
      return 0;
    }) as unknown as typeof setTimeout;
    for (const message of ['服务已重启，请重试', undefined]) {
      let calls = 0;
      globalThis.fetch = async () => {
        calls++;
        return Response.json(calls === 1
          ? { taskId: 'interrupted-task' }
          : { status: 'interrupted', progress: 35, result: null, message });
      };
      const response = await POST(new NextRequest('http://localhost/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ videoUrl: '/uploads/fixture.mp4', keySteps: ['步骤1', '步骤2'] }),
      }));
      const events = (await response.text()).split('\n\n');
      const errorEvent = events.find((event) => event.startsWith('event: error\n'));
      assert.ok(errorEvent);
      const error = JSON.parse(errorEvent.split('\ndata: ')[1]);
      assert.match(error.message, /重试/);
      if (message) assert.equal(error.message, message);
      assert.equal(calls, 2, 'stop after the first interrupted status');
      assert.ok(!events.some((event) => event.startsWith('event: result\n')));
    }
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalTimeout;
  }
});
