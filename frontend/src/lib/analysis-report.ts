export interface ActionItem {
  time: string;
  action: string;
  status: 'correct' | 'warning' | 'error';
  detail: string;
  start?: number;
  end?: number;
}

export interface EvidenceItem {
  actionId?: string;
  label?: string;
  start: number;
  end: number;
  confidence?: number;
}

export interface ReportStep {
  name: string;
  start?: number;
  end?: number;
  duration?: number;
  score?: number | null;
  status?: string;
  detected?: boolean;
  evidence?: EvidenceItem[];
}

export interface AnalysisReport {
  overallScore: number | null;
  completenessScore: number | null;
  complianceScore: number | null;
  operationScore: number | null;
  safetyScore: number | null;
  scoringStatus: string;
  recognizedActions: ActionItem[];
  completedSteps: string[];
  missingSteps: string[];
  issues: string[];
  suggestions: string[];
  summary: string;
  scoreDetails: { name: string; score: number | null; maxScore: number | null; detail: string; evidence: EvidenceItem[] }[];
  rawSteps: ReportStep[];
  deductions: { reason: string; points: number; time?: number }[];
  recognitionCoverage: number | null;
}

function record(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null ? value as Record<string, unknown> : {};
}

function number(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function records(value: unknown): Record<string, unknown>[] {
  return Array.isArray(value) ? value.map(record) : [];
}

function evidence(value: unknown): EvidenceItem[] {
  return records(value).flatMap(item => {
    const start = number(item.start), end = number(item.end);
    return start === null || end === null ? [] : [{
      start, end, actionId: typeof item.actionId === 'string' ? item.actionId : undefined,
      label: typeof item.label === 'string' ? item.label : undefined,
      confidence: number(item.confidence) ?? undefined,
    }];
  });
}

export function createAnalysisReport(value: unknown): AnalysisReport {
  const result = record(value);
  const steps = records(result.steps);
  const detected = (step: Record<string, unknown>) => step.detected === true;
  const completeness = steps.length ? Math.round(steps.filter(detected).length / steps.length * 100) : null;
  return {
    overallScore: number(result.overallScore),
    completenessScore: number(result.completenessScore) ?? (result.scoringStatus === 'insufficient_evidence' ? null : completeness),
    complianceScore: number(result.complianceScore),
    operationScore: number(result.operationScore),
    safetyScore: number(result.safetyScore),
    scoringStatus: typeof result.scoringStatus === 'string' ? result.scoringStatus : 'provisional',
    recognitionCoverage: number(result.recognitionCoverage),
    recognizedActions: records(result.actionSegments).map(segment => ({
      time: `${segment.start}–${segment.end}s`, action: String(segment.label ?? segment.actionId ?? '未命名动作'),
      start: number(segment.start) ?? undefined, end: number(segment.end) ?? undefined,
      status: 'warning',
      detail: `模型候选，置信度 ${Math.round((number(segment.confidence) ?? 0) * 100)}%，请结合视频复核`,
    })),
    completedSteps: steps.filter(detected).map(step => String(step.name)),
    missingSteps: steps.filter(step => !detected(step)).map(step => String(step.name)),
    scoreDetails: steps.map(step => ({
      name: String(step.name), score: number(step.score), maxScore: number(step.maxScore),
      detail: typeof step.scoreDetail === 'string' ? step.scoreDetail : '', evidence: evidence(step.evidence),
    })),
    rawSteps: steps.map(step => ({
      name: String(step.name), score: number(step.score), status: String(step.status ?? ''),
      start: number(step.start) ?? undefined, end: number(step.end) ?? undefined,
      duration: number(step.duration) ?? undefined, detected: detected(step), evidence: evidence(step.evidence),
    })),
    issues: [
      ...steps.filter(step => typeof step.issue === 'string').map(step => `${step.name}: ${step.issue}`),
      ...(Array.isArray(result.warnings) ? result.warnings.filter((item): item is string => typeof item === 'string') : []),
    ],
    deductions: records(result.deductions).map(item => ({
      reason: String(item.reason ?? ''), points: number(item.points) ?? 0, time: number(item.time) ?? undefined,
    })),
    suggestions: [
      ...(typeof record(result.rubric).name === 'string' ? [`评分依据：${record(result.rubric).name}；每对倒序步骤扣 ${record(result.rubric).sequencePenalty ?? 0} 分。`] : []),
      ...(Array.isArray(record(result.recognition).limitations)
        ? (record(result.recognition).limitations as unknown[]).filter((item): item is string => typeof item === 'string') : []),
      '当前分数仅评价有证据支持的步骤完成情况与顺序；动作细节、数据正确性和安全性需分别复核。',
    ],
    summary: typeof result.summary === 'string' ? result.summary : '分析完成，请复核动作和步骤证据。',
  };
}
