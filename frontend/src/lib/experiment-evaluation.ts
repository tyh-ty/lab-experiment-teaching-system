export interface ExperimentEvidence {
  id: string;
  label: string;
  start: number;
  end: number;
  confidence: number;
  source?: string;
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
