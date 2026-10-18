import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createAnalysisReport } from './analysis-report';

test('a real zero is retained and unavailable dimensions stay unscored', () => {
  const report = createAnalysisReport({ overallScore: 0, steps: [] });
  assert.equal(report.overallScore, 0);
  assert.equal(report.complianceScore, null);
  assert.equal(report.operationScore, null);
  assert.equal(report.safetyScore, null);
});

test('uncertain recognition stays pending instead of receiving a default grade', () => {
  const report = createAnalysisReport({ overallScore: null, scoringStatus: 'insufficient_evidence', steps: [] });
  assert.equal(report.overallScore, null);
  assert.equal(report.scoringStatus, 'insufficient_evidence');
});

test('actions are rendered from observed segments, not named after expected steps', () => {
  const report = createAnalysisReport({
    overallScore: 0,
    actionSegments: [{ id: 'a1', actionId: 'write', label: '记录数据', start: 2, end: 4, confidence: .9 }],
    steps: [{ name: '测量摆长', detected: false, score: 0, status: 'not_observed', evidence: [] }],
  });
  assert.equal(report.recognizedActions[0].action, '记录数据');
  assert.deepEqual(report.completedSteps, []);
  assert.equal(report.scoreDetails[0].score, 0);
  assert.equal(report.recognizedActions[0].start, 2);
});

test('detected steps count as completed even when order deductions apply', () => {
  const report = createAnalysisReport({
    overallScore: 95,
    steps: [{ name: '记录', detected: true, score: 10, status: 'warning', evidence: [{ start: 3, end: 4 }] }],
  });
  assert.equal(report.completedSteps.length, 1);
  assert.equal(report.completenessScore, 100);
});
