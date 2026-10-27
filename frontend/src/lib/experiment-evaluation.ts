export interface ExperimentEvidence {
  id: string;
  label: string;
  start: number;
  end: number;
  confidence: number;
  source?: string;
}

export const EXPERIMENT_ACTION_LABELS: Record<string, string> = {
  weighing: '称量', liquid_stirring: '加液与搅拌', heating: '加热相关操作',
  filtration: '过滤相关操作', ph_paper: '试纸操作', solid_handling: '固体查看与转移',
  pipette: '滴管操作', fine_tools: '镊子与解剖针操作', microscope: '显微镜相关操作',
  screen_imaging: '显微成像屏幕', chromatography_column: '色谱柱相关操作',
  tlc_plate: '薄层板画面', background: '背景或遮挡', unknown: '无法判断',
};

/** Public uploads written after production startup need a dynamic file reader. */
export function uploadedVideoPlaybackUrl(videoUrl: string): string {
  const match = /^\/uploads\/([^/\\]+)$/.exec(videoUrl);
  return match ? `/api/uploaded-videos/${encodeURIComponent(match[1])}` : videoUrl;
}

export interface EvaluatedStep {
  id: string;
  name: string;
  maxScore: number;
  score: number | null;
  status: string;
  reason: string;
  qualityChecks: string[];
  evidence: ExperimentEvidence[];
  reviewComment?: string;
}

export interface ExperimentEvaluation {
  protocolId: string;
  experimentName: string;
  rubricVersion: string;
  rubricStatus: string;
  inferenceSupported?: boolean;
  overallScore: number | null;
  reviewedPoints: number;
  reviewedMaxPoints: number;
  pendingPoints: number;
  requiresReview: boolean;
  orderWarnings: string[];
  unexpectedObservations: ExperimentEvidence[];
  steps: EvaluatedStep[];
  modelInfo?: { name?: string; error?: string; note?: string } | null;
}

export function experimentReport(evaluation: ExperimentEvaluation) {
  const reviewed = evaluation.steps.filter((step) => step.score !== null);
  return {
    overallScore: evaluation.overallScore,
    completenessScore: null,
    complianceScore: null,
    operationScore: null,
    safetyScore: null,
    recognizedActions: evaluation.steps.flatMap((step) => step.evidence.map((evidence) => ({
      time: `${evidence.start.toFixed(1)}–${evidence.end.toFixed(1)}s`,
      action: step.name, status: 'warning' as const,
      detail: '相关动作候选，需结合本实验的评分要求复核',
    }))),
    completedSteps: reviewed.filter((step) => step.score === step.maxScore).map((step) => step.name),
    missingSteps: reviewed.filter((step) => step.score === 0).map((step) => step.name),
    issues: evaluation.orderWarnings,
    suggestions: ['逐步回看视频，按本实验评分项确认分数；无法判断的步骤保留待复核。'],
    summary: `${evaluation.experimentName}：已复核 ${evaluation.reviewedMaxPoints}/100 分的评分项，待复核 ${evaluation.pendingPoints} 分。`,
    scoreDetails: evaluation.steps.map((step) => ({
      name: step.name, score: step.score, maxScore: step.maxScore,
      detail: step.reviewComment || step.reason, evidence: step.evidence,
    })),
  };
}
