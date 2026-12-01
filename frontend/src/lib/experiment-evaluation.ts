export interface ExperimentEvidence {
  id: string;
  label: string;
  start: number;
  end: number;
  confidence: number;
  source?: string;
}

export const EXPERIMENT_ACTION_LABELS: Record<string, string> = {
  weigh: '称量', stir_mix: '搅拌混合', pour_transfer: '倒液转移', heat: '加热', filter: '过滤',
  ph_paper: '试纸操作', solid_handling: '固体转移', drip_titrate: '滴加滴定', fine_tools: '镊子与解剖针操作',
  microscope_operate: '显微镜操作', observe_result: '观察现象', chromatography: '色谱柱操作', tlc: '薄层板',
  handle_equipment: '摆放操作器材', read_instrument: '读取仪器', adjust_instrument: '调节仪器', write_record: '记录绘图',
  measure_length: '测量摆长', measure_diameter: '测量摆球直径', release_timing: '释放并开始计时', observe_timing: '观察并累计计时',
  pull_scale: '拉测力计', hang_weight: '挂钩码', wire_connect: '连接电路', insert_pin: '插大头针',
  background: '背景或遮挡', unknown: '无法判断',
};

/** Public uploads written after production startup need a dynamic file reader. */
export function uploadedVideoPlaybackUrl(videoUrl: string): string {
  const match = /^\/uploads\/([^/\\]+)$/.exec(videoUrl);
  return match ? `/api/uploaded-videos/${encodeURIComponent(match[1])}` : videoUrl;
}

export interface StepScoreBreakdown {
  presence: number;
  adequacy: number;
  adequacyRatio: number;
  reliability: number;
  highConfidenceRatio: number;
  order: number | null;
  orderRatio: number | null;
}

export interface StepQualityProxy {
  kind: string;
  score: number;
  summary: string;
  details?: Record<string, unknown>;
}

export interface EvaluatedStep {
  id: string;
  name: string;
  maxScore: number;
  score: number | null;
  status: string;
  acceptedLabels?: string[];
  heuristicOnly?: boolean;
  qualityProxy?: StepQualityProxy | null;
  reason: string;
  qualityChecks: string[];
  evidence: ExperimentEvidence[];
  scoreBreakdown?: StepScoreBreakdown;
  reviewComment?: string;
}

export interface ExperimentEvaluation {
  protocolId: string;
  experimentName: string;
  experimentTier?: string | null;
  rubricVersion: string;
  rubricStatus: string;
  scoringMode?: 'automatic';
  inferenceSupported?: boolean;
  accuracyNote?: string | null;
  scoringNote?: string | null;
  overallScore: number | null;
  scoredPoints: number;
  scoredMaxPoints: number;
  pendingPoints: number;
  requiresReview: boolean;
  orderPenalty: number;
  orderWarnings: string[];
  unexpectedObservations: ExperimentEvidence[];
  steps: EvaluatedStep[];
  modelInfo?: { name?: string; error?: string; note?: string } | null;
}

export function experimentScorePresentation(evaluation: ExperimentEvaluation) {
  const { steps } = evaluation;
  const maxPoints = (rows: EvaluatedStep[]) => rows.reduce((total, step) => total + step.maxScore, 0);
  const automatic = steps.filter((step) => step.status === 'auto_scored' && step.score != null);
  const reviewed = steps.filter((step) => step.status === 'reviewed' && step.score != null);
  const pending = steps.filter((step) => step.score == null);
  const legacy = evaluation.rubricStatus === 'draft_requires_teacher_confirmation';
  const details: string[] = [];
  if (!legacy) {
    const total = maxPoints(steps);
    const hasCapability = steps.every((step) => Array.isArray(step.acceptedLabels)
      || step.status === 'auto_scored' || step.status === 'not_assessable');
    if (hasCapability) {
      const eligible = steps.filter((step) => step.acceptedLabels === undefined
        ? step.status === 'auto_scored' : step.acceptedLabels.length > 0);
      details.push(`模型可评 ${eligible.length}/${steps.length} 步（${maxPoints(eligible)}/${total} 分）`);
    } else {
      details.push(`共 ${steps.length} 步（${total} 分），历史记录缺少完整的模型可评范围`);
    }
    details.push(`采用自动评分 ${automatic.length} 步（满分 ${maxPoints(automatic)} 分）`);
  }
  if (reviewed.length) details.push(`教师已评 ${reviewed.length} 步（满分 ${maxPoints(reviewed)} 分）`);
  if (pending.length) details.push(`待人工评分 ${pending.length} 步（满分 ${maxPoints(pending)} 分）`);
  if (!legacy && pending.length && evaluation.overallScore !== null) {
    details.push(`已评步骤实得 ${evaluation.scoredPoints}/${evaluation.scoredMaxPoints} 分`);
  }

  let scoreLabel = '自动总分';
  if (evaluation.overallScore === null) scoreLabel = legacy ? '尚无总分' : '无法打分';
  else if (pending.length) scoreLabel = '已评步骤折算分';
  else if (legacy || reviewed.length) scoreLabel = '评定总分';
  return { scoreLabel, description: details.join('，'), reviewed: reviewed.length, pending };
}

export function experimentReport(evaluation: ExperimentEvaluation) {
  const scored = evaluation.steps.filter((step) => step.score !== null);
  const { scoreLabel, description } = experimentScorePresentation(evaluation);
  return {
    overallScore: evaluation.overallScore,
    completenessScore: null,
    complianceScore: null,
    operationScore: null,
    safetyScore: null,
    recognizedActions: evaluation.steps.flatMap((step) => step.evidence.map((evidence) => ({
      time: `${evidence.start.toFixed(1)}–${evidence.end.toFixed(1)}s`,
      action: step.name, status: 'correct' as const,
      detail: `模型置信度 ${Math.round(evidence.confidence * 100)}%`,
    }))),
    completedSteps: scored.filter((step) => step.score === step.maxScore).map((step) => step.name),
    missingSteps: scored.filter((step) => step.score === 0).map((step) => step.name),
    issues: evaluation.orderWarnings,
    suggestions: [],
    summary: [
      evaluation.experimentName,
      evaluation.overallScore === null ? evaluation.scoringNote || scoreLabel : `${scoreLabel} ${evaluation.overallScore}/100`,
      description,
    ].filter(Boolean).join('。'),
    scoreDetails: evaluation.steps.map((step) => ({
      name: step.name, score: step.score, maxScore: step.maxScore,
      detail: step.reviewComment || step.reason, evidence: step.evidence,
    })),
  };
}
