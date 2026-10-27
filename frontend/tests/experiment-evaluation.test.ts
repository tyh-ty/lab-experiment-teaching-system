import assert from 'node:assert/strict';
import { test } from 'node:test';
import { NextRequest } from 'next/server';

test('experiment report retains unknown points and evidence instead of inventing scores', async () => {
  const { experimentReport } = await import('../src/lib/experiment-evaluation');
  const evaluation = {
    protocolId: 'alum_preparation', experimentName: '制作明矾', rubricVersion: '1',
    rubricStatus: 'draft_requires_teacher_confirmation', overallScore: null,
    reviewedPoints: 0, pendingPoints: 100, reviewedMaxPoints: 0, requiresReview: true,
    orderWarnings: [], unexpectedObservations: [],
    steps: [{ id: 'weigh', name: '称量', maxScore: 15, score: null,
      status: 'observed_candidate', reason: '观察到候选，需复核', qualityChecks: ['复核读数'],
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

test('teacher confirmed zero stays zero and is separate from unknown', async () => {
  const { experimentReport } = await import('../src/lib/experiment-evaluation');
  const report = experimentReport({
    protocolId: 'custom', experimentName: '自定义实验', rubricVersion: '1', rubricStatus: 'draft_requires_teacher_confirmation',
    overallScore: 0, reviewedPoints: 0, reviewedMaxPoints: 100, pendingPoints: 0, requiresReview: false,
    orderWarnings: [], unexpectedObservations: [],
    steps: [{ id: 's1', name: '读取数据', maxScore: 100, score: 0, status: 'reviewed',
      reason: '教师确认未完成', qualityChecks: [], evidence: [] }],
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
          rubricVersion: '1', rubricStatus: 'draft_requires_teacher_confirmation', overallScore: null,
          reviewedPoints: 0, reviewedMaxPoints: 0, pendingPoints: 100, requiresReview: true,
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
