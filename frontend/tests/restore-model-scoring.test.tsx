import assert from 'node:assert/strict';
import { test } from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { NextRequest } from 'next/server';
import type { ExperimentEvaluation } from '../src/lib/experiment-evaluation';

(globalThis as { React?: typeof React }).React = React;

const legacy: ExperimentEvaluation = {
  protocolId: 'mechanics', experimentName: '单摆周期测量', rubricVersion: 'experiment-rubric-v1',
  rubricStatus: 'draft_requires_teacher_confirmation', overallScore: null,
  scoredPoints: 0, scoredMaxPoints: 0, pendingPoints: 100, requiresReview: true,
  orderPenalty: 0, orderWarnings: [], unexpectedObservations: [],
  steps: [{ id: 'step-1', name: '测量摆线长度', maxScore: 100, score: null,
    status: 'manual_review', reason: '该评分项需教师回看，当前模型无法独立判断', qualityChecks: [], evidence: [] }],
};

test('restored manual results offer model reanalysis using the same video', async () => {
  const { ExperimentEvaluationView } = await import('../src/components/panels/experiment-evaluation-view');
  const html = renderToStaticMarkup(<ExperimentEvaluationView evaluation={legacy} revision={0} taskId="t"
    videoUrl="/uploads/old.mp4" onSaved={() => undefined} onReset={() => undefined} onReanalyze={() => undefined} />);
  assert.match(html, /历史人工评分结果/);
  assert.match(html, /使用模型重新评分/);
  assert.doesNotMatch(html, /单摆周期测量 · 自动评分/);
});

test('a stale backend manual response cannot masquerade as completed model scoring', async () => {
  const { POST } = await import('../src/app/api/analyze/route');
  const originalFetch = globalThis.fetch;
  const originalTimeout = globalThis.setTimeout;
  try {
    globalThis.setTimeout = ((callback: () => void) => { callback(); return 0; }) as unknown as typeof setTimeout;
    globalThis.fetch = async (_input, options) => Response.json(options?.method === 'POST'
      ? { taskId: 'a'.repeat(32) }
      : { status: 'completed', result: { experimentEvaluation: legacy } });
    const response = await POST(new NextRequest('http://localhost/api/analyze', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ typeId: 'mechanics', videoUrl: '/uploads/old.mp4' }),
    }));
    const events = await response.text();
    assert.match(events, /event: error/);
    assert.match(events, /重启后端/);
    assert.doesNotMatch(events, /event: result/);
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalTimeout;
  }
});
