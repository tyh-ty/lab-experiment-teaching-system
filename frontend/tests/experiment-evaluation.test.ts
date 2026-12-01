import assert from 'node:assert/strict';
import { test } from 'node:test';
import { NextRequest } from 'next/server';

test('experiment report keeps a failed run unscored instead of inventing scores', async () => {
  const { experimentReport } = await import('../src/lib/experiment-evaluation');
  const evaluation = {
    protocolId: 'alum_preparation', experimentName: '制作明矾', rubricVersion: '1',
    rubricStatus: 'draft', overallScore: null,
    scoredPoints: 0, pendingPoints: 100, scoredMaxPoints: 0, requiresReview: false,
    orderPenalty: 0, orderWarnings: [], unexpectedObservations: [],
    steps: [{ id: 'weigh', name: '称量', maxScore: 15, score: null,
      status: 'not_scored', reason: '动作识别未完成', qualityChecks: ['复核读数'],
      evidence: [{ id: 'e1', label: 'weighing', start: 3, end: 6, confidence: 0.9 }] }],
  };
  const report = experimentReport(evaluation);
  assert.equal(report.overallScore, null);
  assert.equal(report.safetyScore, null);
  assert.equal(report.complianceScore, null);
  assert.equal(report.scoreDetails[0].score, null);
  assert.equal(report.scoreDetails[0].maxScore, 15);
  assert.equal(report.scoreDetails[0].evidence[0].start, 3);
  assert.deepEqual(report.completedSteps, []);
  assert.deepEqual(report.missingSteps, []);
});

test('automatic zero stays zero and is separate from unscored', async () => {
  const { experimentReport } = await import('../src/lib/experiment-evaluation');
  const report = experimentReport({
    protocolId: 'custom', experimentName: '自定义实验', rubricVersion: '1', rubricStatus: 'draft',
    overallScore: 0, scoredPoints: 0, scoredMaxPoints: 100, pendingPoints: 0, requiresReview: false,
    orderPenalty: 0, orderWarnings: [], unexpectedObservations: [],
    steps: [{ id: 's1', name: '读取数据', maxScore: 100, score: 0, status: 'auto_scored',
      reason: '未识别到可靠的相关动作，记 0 分', qualityChecks: [], evidence: [] }],
  });
  assert.equal(report.overallScore, 0);
  assert.equal(report.scoreDetails[0].score, 0);
  assert.deepEqual(report.missingSteps, ['读取数据']);
});

test('selected experiment reaches the experiment endpoint and SSE preserves step evidence', async () => {
  const { POST } = await import('../src/app/api/analyze/route');
  const originalFetch = globalThis.fetch;
  const originalTimeout = globalThis.setTimeout;
  let submitted: Record<string, unknown> = {};
  try {
    globalThis.setTimeout = ((callback: () => void) => { callback(); return 0; }) as unknown as typeof setTimeout;
    globalThis.fetch = async (input, options) => {
      if (options?.method === 'POST') {
        assert.ok(String(input).endsWith('/api/analyze/experiment'));
        submitted = JSON.parse(String(options.body)) as Record<string, unknown>;
        return Response.json({ taskId: 'a'.repeat(32) });
      }
      return Response.json({ status: 'completed', result: {
        experimentEvaluation: { protocolId: 'hydra_acid', experimentName: '探究酸对水螅的影响',
          rubricVersion: '1', rubricStatus: 'draft', overallScore: null,
          scoredPoints: 0, scoredMaxPoints: 0, pendingPoints: 100, requiresReview: false, orderPenalty: 0,
          steps: [{ id: 'pipette', name: '取样与滴加', maxScore: 25, score: null, status: 'unobserved',
            reason: '未观察到，需复核', qualityChecks: [], evidence: [] }],
          orderWarnings: [], unexpectedObservations: [] }, reviewRevision: 0,
      } });
    };
    const response = await POST(new NextRequest('http://localhost/api/analyze', { method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ typeId: 'hydra_acid', videoUrl: '/uploads/hydra.mp4' }) }));
    const events = (await response.text()).split('\n\n');
    const resultEvent = events.find((event) => event.startsWith('event: result\n'));
    assert.ok(resultEvent);
    const data = JSON.parse(resultEvent.split('\ndata: ')[1]);
    assert.equal(data.evaluation.protocolId, 'hydra_acid');
    assert.equal(data.report.overallScore, null);
    assert.equal(data.taskId, 'a'.repeat(32));
    assert.equal(submitted.typeId, 'hydra_acid');
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalTimeout;
  }
});

test('analyze rejects traversal beyond uploaded videos before submitting a task', async () => {
  const { POST } = await import('../src/app/api/analyze/route');
  const response = await POST(new NextRequest('http://localhost/api/analyze', { method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ typeId: 'hydra_acid', videoUrl: '/uploads/../../secret.mp4' }) }));
  assert.equal(response.status, 400);
});
