import assert from 'node:assert/strict';
import { test } from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import type { ExperimentEvaluation } from '../src/lib/experiment-evaluation';

(globalThis as { React?: typeof React }).React = React;

const evaluation: ExperimentEvaluation = {
  protocolId: 'mechanics', experimentName: '力学实验 - 单摆周期测量', rubricVersion: '1', rubricStatus: 'draft',
  accuracyNote: '动作识别准确率 27.51%（6 段未参与训练的单摆视频）', scoringNote: null,
  overallScore: 50, scoredPoints: 55, scoredMaxPoints: 100, pendingPoints: 0, requiresReview: false, orderPenalty: 5,
  orderWarnings: ['顺序异常：记录实验数据早于观察摆动并累计计时，扣 5 分'], unexpectedObservations: [],
  steps: [{ id: 'length', name: '测量摆长', maxScore: 25, score: 25, status: 'auto_scored',
    reason: '识别到相关动作共 3.0 秒，得满分', qualityChecks: ['读数是否正确需另行核对'],
    evidence: [{ id: 'a', label: 'measure_length', start: 1, end: 4, confidence: 0.9 }] }],
};

async function render(value: ExperimentEvaluation) {
  const { ExperimentEvaluationView } = await import('../src/components/panels/experiment-evaluation-view');
  return renderToStaticMarkup(<ExperimentEvaluationView evaluation={value} revision={0} taskId="t" videoUrl={null}
    onSaved={() => undefined} onReset={() => undefined} />);
}

test('the page shows the automatic score without asking a teacher to confirm anything', async () => {
  const html = await render(evaluation);
  assert.match(html, /自动总分/);
  assert.match(html, />50</);
  assert.match(html, /27\.51%/);
  assert.match(html, /已扣 5 分/);
  assert.doesNotMatch(html, /我已核对|待复核|教师复核/);
});

test('the page says why it cannot score instead of showing zero', async () => {
  const html = await render({ ...evaluation, overallScore: null, scoredMaxPoints: 0, orderPenalty: 0,
    scoringNote: '此实验还没有动作识别模型，无法自动打分', orderWarnings: [] });
  assert.match(html, /无法打分/);
  assert.match(html, /还没有动作识别模型/);
});

const planaria: ExperimentEvaluation = {
  ...evaluation, protocolId: 'planaria_cutting', experimentName: '切割涡虫',
  accuracyNote: null, overallScore: 100, scoredPoints: 40, scoredMaxPoints: 40,
  pendingPoints: 60, orderPenalty: 0, orderWarnings: [],
  steps: [
    { name: '材料与工具准备', maxScore: 20, assessed: false },
    { name: '切割相关操作', maxScore: 40, assessed: true },
    { name: '切割后样本观察', maxScore: 20, assessed: false },
    { name: '结果记录与整理', maxScore: 20, assessed: false },
  ].map(({ name, maxScore, assessed }, index) => ({
    id: String(index), name, maxScore, score: assessed ? 40 : null,
    acceptedLabels: assessed ? ['fine_tools'] : [], status: assessed ? 'auto_scored' : 'not_assessable',
    reason: '模型原始判断', qualityChecks: [], evidence: [],
  })),
};

test('partial model coverage accompanies the normalized score on the page and in the exported report', async () => {
  const { experimentReport } = await import('../src/lib/experiment-evaluation');
  for (const text of [await render(planaria), experimentReport(planaria).summary]) {
    assert.match(text, /已评步骤折算分/);
    assert.match(text, /模型可评 1\/4 步（40\/100 分）/);
    assert.match(text, /采用自动评分 1 步（满分 40 分）/);
    assert.match(text, /待人工评分 3 步（满分 60 分）/);
    assert.match(text, /已评步骤实得 40\/40 分/);
  }
  assert.match(await render(planaria), /待评分步骤包括材料与工具准备、切割后样本观察、结果记录与整理/);
});

test('teacher scores are counted separately, including zero on a previously unassessable step', async () => {
  const steps = planaria.steps.map((step, i) => i < 2 ? { ...step, score: 0, status: 'reviewed' } : step);
  const html = await render({ ...planaria, steps, scoredPoints: 0, scoredMaxPoints: 60, pendingPoints: 40, overallScore: 0 });
  assert.match(html, /模型可评 1\/4 步/);
  assert.match(html, /采用自动评分 0 步/);
  assert.match(html, /教师已评 2 步（满分 60 分）/);
  assert.match(html, /待人工评分 2 步/);
  assert.match(html, /含教师评分/);
  assert.match(html, /模型原判说明/);
});

test('failed inference and older manual reviews do not gain automatic coverage', async () => {
  const failed = { ...planaria, overallScore: null, scoredPoints: 0, scoredMaxPoints: 0,
    pendingPoints: 100, scoringNote: '本次推理失败', steps: planaria.steps.map((step) => ({
      ...step, score: null, status: step.acceptedLabels?.length ? 'not_scored' : 'not_assessable',
    })) };
  const html = await render(failed);
  assert.match(html, /本次推理失败/);
  assert.match(html, /模型可评 1\/4 步/);
  assert.match(html, /采用自动评分 0 步/);
  assert.match(html, /待人工评分 4 步/);
  const legacy = await render({ ...failed, rubricStatus: 'draft_requires_teacher_confirmation',
    steps: [{ ...failed.steps[0], acceptedLabels: undefined, score: 0, status: 'reviewed' }] });
  assert.match(legacy, /历史人工评分/);
  assert.doesNotMatch(legacy, /模型可评|采用自动评分/);
});

test('experiment tier, heuristic hint and quality proxy render without review blocking', async () => {
  const html = await render({
    ...evaluation,
    experimentTier: 'tier1_auto',
    steps: [
      {
        ...evaluation.steps[0],
        heuristicOnly: true,
        qualityProxy: { kind: 'microscope_focus', score: 0.86, summary: '显微画面清晰度良好（Laplacian=182.4）' },
      },
    ],
  });
  assert.match(html, /核心已验证模型/);
  assert.match(html, /该项基于动作线索自动估算/);
  assert.match(html, /画面质量代理：显微画面清晰度良好/);
  assert.doesNotMatch(html, /待教师确认|教师复核|待复核/);
});
