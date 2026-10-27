import assert from 'node:assert/strict';
import { test } from 'node:test';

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
