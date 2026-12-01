'use client';

import { useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Clock,
  Film,
  PenLine,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import {
  EXPERIMENT_ACTION_LABELS,
  experimentScorePresentation,
  uploadedVideoPlaybackUrl,
  type ExperimentEvaluation,
  type ExperimentEvidence,
} from '@/lib/experiment-evaluation';

type ExperimentStepScore = ExperimentEvaluation['steps'][number];

const STATUS_META: Record<string, { label: string; badge: string; bar: string; dot: string }> = {
  auto_scored: {
    label: '自动评分',
    badge: 'border-emerald-200 bg-emerald-50 text-emerald-700',
    bar: 'bg-emerald-500',
    dot: 'bg-emerald-500',
  },
  reviewed: {
    label: '老师已改分',
    badge: 'border-primary/30 bg-primary/10 text-primary',
    bar: 'bg-primary',
    dot: 'bg-primary',
  },
  not_assessable: {
    label: '模型无法识别',
    badge: 'border-slate-200 bg-slate-100 text-slate-600',
    bar: 'bg-slate-400',
    dot: 'bg-slate-400',
  },
  not_scored: {
    label: '未打分',
    badge: 'border-amber-200 bg-amber-50 text-amber-700',
    bar: 'bg-amber-500',
    dot: 'bg-amber-500',
  },
};

const TIER_META: Record<string, { label: string; badge: string }> = {
  tier1_auto: {
    label: '核心已验证模型',
    badge: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  },
  tier1_candidate: {
    label: '核心候选模型',
    badge: 'border-sky-200 bg-sky-50 text-sky-700',
  },
  tier2_assisted: {
    label: '扩展实验模型',
    badge: 'border-slate-200 bg-slate-100 text-slate-600',
  },
};

const TIMELINE_COLORS = [
  'bg-blue-500/85 hover:bg-blue-600',
  'bg-emerald-500/85 hover:bg-emerald-600',
  'bg-amber-500/85 hover:bg-amber-600',
  'bg-violet-500/85 hover:bg-violet-600',
  'bg-cyan-500/85 hover:bg-cyan-600',
  'bg-rose-500/85 hover:bg-rose-600',
];

function formatTime(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return m > 0 ? `${m}:${r.toFixed(1).padStart(4, '0')}` : `${r.toFixed(1)}s`;
}

function stepVisualTone(step: ExperimentStepScore) {
  if (step.status === 'reviewed') {
    return {
      accent: 'bg-primary',
      pill: STATUS_META.reviewed.badge,
      label: '老师已改分',
      scoreClass: 'text-primary',
      progress: 'bg-primary',
      numBg: 'bg-primary/10 text-primary border-primary/20',
      icon: 'reviewed' as const,
    };
  }
  if (step.score === null) {
    return {
      accent: 'bg-slate-300',
      pill: STATUS_META.not_assessable.badge,
      label: STATUS_META[step.status]?.label || '未计分',
      scoreClass: 'text-slate-500',
      progress: 'bg-slate-300',
      numBg: 'bg-slate-100 text-slate-600 border-slate-200',
      icon: 'none' as const,
    };
  }
  const ratio = step.maxScore > 0 ? step.score / step.maxScore : 0;
  if (ratio >= 0.999) {
    return {
      accent: 'bg-emerald-500',
      pill: 'border-emerald-200 bg-emerald-50 text-emerald-700',
      label: '已达满分',
      scoreClass: 'text-emerald-700',
      progress: 'bg-emerald-500',
      numBg: 'bg-emerald-50 text-emerald-700 border-emerald-200',
      icon: 'full' as const,
    };
  }
  if (ratio > 0) {
    return {
      accent: 'bg-amber-500',
      pill: 'border-amber-200 bg-amber-50 text-amber-700',
      label: '部分得分',
      scoreClass: 'text-amber-700',
      progress: 'bg-amber-500',
      numBg: 'bg-amber-50 text-amber-700 border-amber-200',
      icon: 'partial' as const,
    };
  }
  return {
    accent: 'bg-rose-400',
    pill: 'border-rose-200 bg-rose-50 text-rose-700',
    label: '未识别 / 0分',
    scoreClass: 'text-rose-600',
    progress: 'bg-rose-400',
    numBg: 'bg-rose-50 text-rose-700 border-rose-200',
    icon: 'zero' as const,
  };
}

export function ExperimentEvaluationView({
  evaluation,
  revision,
  taskId,
  videoUrl,
  onSaved,
  onReset,
  onReanalyze,
  safetyAnalysis,
}: {
  evaluation: ExperimentEvaluation;
  revision: number;
  taskId: string;
  videoUrl: string | null;
  onSaved: (value: ExperimentEvaluation, revision: number) => void;
  onReset: () => void;
  onReanalyze?: () => void;
  safetyAnalysis?: Record<string, unknown> | null;
}) {
  const player = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);
  const [videoDuration, setVideoDuration] = useState<number>(0);
  const [activeClipId, setActiveClipId] = useState<string | null>(null);
  const [activeClipLabel, setActiveClipLabel] = useState<string | null>(null);
  const [expandedSteps, setExpandedSteps] = useState<Record<string, boolean>>({});
  const [draft, setDraft] = useState(() =>
    Object.fromEntries(
      evaluation.steps.map((step) => [
        step.id,
        { score: step.score === null ? '' : String(step.score), comment: step.reviewComment || '' },
      ]),
    ),
  );
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const [conflict, setConflict] = useState(false);
  const legacy = evaluation.rubricStatus === 'draft_requires_teacher_confirmation';
  const coverage = experimentScorePresentation(evaluation);

  const summary = useMemo(() => {
    let fullCount = 0;
    let zeroCount = 0;
    let totalEvidenceSec = 0;
    let maxEnd = 0;
    const timeline: {
      id: string;
      stepIndex: number;
      stepName: string;
      evidence: ExperimentEvidence;
      colorClass: string;
    }[] = [];

    evaluation.steps.forEach((step, idx) => {
      if (step.score !== null && step.maxScore > 0) {
        if (step.score >= step.maxScore - 1e-6) fullCount += 1;
        else if (step.score <= 1e-6) zeroCount += 1;
      }
      step.evidence.forEach((ev) => {
        totalEvidenceSec += Math.max(0, ev.end - ev.start);
        if (ev.end > maxEnd) maxEnd = ev.end;
        timeline.push({
          id: ev.id,
          stepIndex: idx,
          stepName: step.name,
          evidence: ev,
          colorClass: TIMELINE_COLORS[idx % TIMELINE_COLORS.length],
        });
      });
    });

    return {
      fullCount,
      zeroCount,
      totalSteps: evaluation.steps.length,
      totalEvidenceSec,
      timelineSpan: Math.max(videoDuration, maxEnd, 1),
      timeline,
    };
  }, [evaluation.steps, videoDuration]);

  function replay(evidence: ExperimentEvidence, label?: string) {
    setActiveClipId(evidence.id);
    setActiveClipLabel(label ? `${label} · ${formatTime(evidence.start)}–${formatTime(evidence.end)}` : `${formatTime(evidence.start)}–${formatTime(evidence.end)}`);
    if (!player.current) return;
    stopAt.current = evidence.end;
    player.current.currentTime = evidence.start;
    player.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    void player.current.play().catch(() => {
      /* Native playback controls remain available. */
    });
  }

  function toggleStepEdit(stepId: string) {
    setExpandedSteps((prev) => ({ ...prev, [stepId]: !prev[stepId] }));
  }

  async function save() {
    setError(null);
    setSaved(false);
    const reviews = evaluation.steps.map((step) => ({
      stepId: step.id,
      score: draft[step.id].score.trim() === '' ? null : Number(draft[step.id].score),
      comment: draft[step.id].comment,
    }));
    if (
      reviews.some(
        (review, index) =>
          review.score !== null &&
          (!Number.isFinite(review.score) || review.score < 0 || review.score > evaluation.steps[index].maxScore),
      )
    ) {
      setError('请检查逐步分数：不能超出该步骤满分。');
      return;
    }
    setSaving(true);
    try {
      const response = await fetch(`/api/analysis-tasks/${taskId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revision, steps: reviews }),
      });
      const data = (await response.json()) as {
        error?: string;
        evaluation?: ExperimentEvaluation;
        revision?: number;
      };
      if (response.status === 409) setConflict(true);
      if (!response.ok || !data.evaluation || data.revision === undefined) {
        throw new Error(data.error || '保存失败');
      }
      onSaved(data.evaluation, data.revision);
      setConflict(false);
      setSaved(true);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '保存失败');
    } finally {
      setSaving(false);
    }
  }

  async function reloadSaved() {
    setSaving(true);
    try {
      const response = await fetch(`/api/analysis-tasks/${taskId}`, { cache: 'no-store' });
      const data = (await response.json()) as {
        error?: string;
        result?: { experimentEvaluation?: ExperimentEvaluation; reviewRevision?: number };
      };
      const latest = data.result?.experimentEvaluation;
      if (!response.ok || !latest) throw new Error(data.error || '读取已保存评分失败');
      setDraft(
        Object.fromEntries(
          latest.steps.map((step) => [
            step.id,
            { score: step.score === null ? '' : String(step.score), comment: step.reviewComment || '' },
          ]),
        ),
      );
      onSaved(latest, data.result?.reviewRevision ?? 0);
      setConflict(false);
      setError(null);
      setSaved(false);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '读取失败');
    } finally {
      setSaving(false);
    }
  }

  const scorePct =
    evaluation.overallScore !== null ? Math.max(0, Math.min(100, evaluation.overallScore)) : 0;

  return (
    <div className="space-y-4">
      {/* Top Score Hero Card */}
      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="bg-gradient-to-r from-primary/[0.07] via-primary/[0.03] to-transparent px-5 py-4">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="min-w-0 flex-1 space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-base font-semibold text-slate-900 sm:text-lg">
                  {evaluation.experimentName}
                </h3>
                <span className="inline-flex items-center gap-1 rounded-full border border-primary/20 bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary">
                  <Sparkles className="h-3 w-3" />
                  {legacy ? '历史人工评分' : coverage.reviewed ? '含教师评分' : 'AI 自动评分'}
                </span>
                {evaluation.experimentTier && TIER_META[evaluation.experimentTier] && (
                  <span
                    className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${TIER_META[evaluation.experimentTier].badge}`}
                  >
                    {TIER_META[evaluation.experimentTier].label}
                  </span>
                )}
              </div>
              {legacy && <p className="text-sm text-slate-600">这是旧流程保存的结果。使用原视频重新运行模型，即可生成自动评分。</p>}
              {evaluation.scoringNote && <p className="text-sm text-slate-600">{evaluation.scoringNote}</p>}
              {coverage.description && <p className="text-sm text-slate-600">{coverage.description}</p>}
              {coverage.pending.length > 0 && (
                <p className="text-xs text-slate-600">待评分步骤包括{coverage.pending.map((step) => step.name).join('、')}。</p>
              )}
              {evaluation.orderPenalty > 0 && (
                <p className="inline-flex items-center gap-1.5 rounded-md bg-orange-50 px-2.5 py-1 text-xs font-medium text-orange-700 border border-orange-200/80">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                  步骤顺序异常，已扣 {evaluation.orderPenalty} 分
                </p>
              )}
              {evaluation.accuracyNote && (
                <p className="text-xs text-slate-500">{evaluation.accuracyNote}</p>
              )}
            </div>

            <div className="flex shrink-0 items-center gap-4 sm:border-l sm:border-slate-200/80 sm:pl-5">
              <div className="text-left sm:text-right">
                <p className="mb-1 text-xs font-medium text-slate-600">{coverage.scoreLabel}</p>
                <div className="flex items-baseline gap-1 sm:justify-end">
                  <span className="text-4xl font-bold tracking-tight tabular-nums text-primary">
                    {evaluation.overallScore ?? '—'}
                  </span>
                  {evaluation.overallScore !== null && (
                    <span className="text-sm font-medium text-slate-400">/ 100</span>
                  )}
                </div>
                <div className="mt-1.5 h-1.5 w-28 overflow-hidden rounded-full bg-slate-200/80">
                  <div
                    className="h-full rounded-full bg-primary transition-all duration-500"
                    style={{ width: `${scorePct}%` }}
                  />
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* KPI Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 bg-slate-50/60 px-5 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-4 text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              已满分 <strong className="font-semibold tabular-nums text-slate-900">{summary.fullCount}</strong> / {summary.totalSteps} 步
            </span>
            {summary.zeroCount > 0 && (
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-rose-400" />
                零分 <strong className="font-semibold tabular-nums text-rose-600">{summary.zeroCount}</strong> 步
              </span>
            )}
            <span className="inline-flex items-center gap-1.5">
              <Clock className="h-3.5 w-3.5 text-slate-400" />
              识别有效动作 <strong className="font-semibold tabular-nums text-slate-900">{summary.totalEvidenceSec.toFixed(1)}s</strong>
            </span>
          </div>
          {onReanalyze && videoUrl && (
            <Button
              size="sm"
              variant="outline"
              disabled={saving}
              onClick={onReanalyze}
              className="h-7 gap-1.5 border-slate-200 bg-white text-xs text-slate-700 hover:border-primary/40 hover:text-primary"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              {legacy ? '使用模型重新评分' : '重新运行评分'}
            </Button>
          )}
        </div>
      </section>

      {evaluation.orderWarnings.length > 0 && (
        <section className="rounded-xl border border-orange-200 bg-orange-50/80 px-4 py-3">
          <div className="flex items-center gap-2 text-sm font-medium text-orange-800">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            步骤顺序异常提醒
          </div>
          <div className="mt-1.5 space-y-1 pl-6 text-xs text-orange-700">
            {evaluation.orderWarnings.map((warning, index) => (
              <p key={index}>{warning}</p>
            ))}
          </div>
        </section>
      )}

      {/* Main Responsive Workspace: Sticky Video Left + Step Cards Right */}
      <div className={videoUrl ? 'grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)] lg:items-start' : 'space-y-4'}>
        {videoUrl && (
          <div className="space-y-4 lg:sticky lg:top-4">
            <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
              <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <Film className="h-4 w-4 text-primary" />
                  实验视频与证据回放
                </div>
                {activeClipLabel && (
                  <span className="truncate rounded-full bg-primary/10 px-2.5 py-0.5 text-xs font-medium text-primary">
                    {activeClipLabel}
                  </span>
                )}
              </div>
              <div className="bg-slate-950 p-2">
                <video
                  ref={player}
                  src={uploadedVideoPlaybackUrl(videoUrl)}
                  controls
                  preload="metadata"
                  className="aspect-video max-h-80 w-full rounded-lg bg-black"
                  onLoadedMetadata={(e) => {
                    const dur = e.currentTarget.duration;
                    if (Number.isFinite(dur) && dur > 0) setVideoDuration(dur);
                  }}
                  onTimeUpdate={() => {
                    if (stopAt.current !== null && player.current && player.current.currentTime >= stopAt.current) {
                      player.current.pause();
                      stopAt.current = null;
                    }
                  }}
                />
              </div>

              {/* Interactive Action Timeline */}
              {summary.timeline.length > 0 && (
                <div className="border-t border-slate-100 px-4 py-3">
                  <div className="mb-1.5 flex items-center justify-between text-xs text-slate-500">
                    <span>动作时间轴（点击色块跳转回放）</span>
                    <span className="font-mono tabular-nums">{formatTime(summary.timelineSpan)}</span>
                  </div>
                  <div className="relative h-5 w-full overflow-hidden rounded-md bg-slate-100 ring-1 ring-inset ring-slate-200/80">
                    {summary.timeline.map((item) => {
                      const left = Math.max(0, Math.min(100, (item.evidence.start / summary.timelineSpan) * 100));
                      const width = Math.max(1.2, Math.min(100 - left, ((item.evidence.end - item.evidence.start) / summary.timelineSpan) * 100));
                      const isActive = activeClipId === item.id;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          title={`步骤 ${item.stepIndex + 1} · ${item.stepName} (${formatTime(item.evidence.start)}–${formatTime(item.evidence.end)})`}
                          onClick={() => replay(item.evidence, `步骤 ${item.stepIndex + 1}`)}
                          style={{ left: `${left}%`, width: `${width}%` }}
                          className={`absolute top-0.5 bottom-0.5 rounded-xs transition-all ${item.colorClass} ${
                            isActive ? 'ring-2 ring-slate-900 ring-offset-1 z-10' : 'opacity-90'
                          }`}
                        />
                      );
                    })}
                  </div>
                </div>
              )}
            </section>

            {/* Unexpected Observations */}
            {evaluation.unexpectedObservations.length > 0 && (
              <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                <h4 className="text-sm font-semibold text-slate-900">其他识别动作（不计分）</h4>
                <p className="mt-0.5 text-xs text-slate-500">检测到但不属于当前实验评分步骤的动作片段。</p>
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  {evaluation.unexpectedObservations.map((evidence) => (
                    <button
                      key={evidence.id}
                      type="button"
                      onClick={() => replay(evidence, EXPERIMENT_ACTION_LABELS[evidence.label] || evidence.label)}
                      className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-xs text-slate-600 transition-colors hover:border-primary/40 hover:bg-primary/5 hover:text-primary"
                    >
                      <Play className="h-3 w-3" />
                      {EXPERIMENT_ACTION_LABELS[evidence.label] || evidence.label} · {formatTime(evidence.start)}
                    </button>
                  ))}
                </div>
              </section>
            )}

            {/* Safety Analysis */}
            {safetyAnalysis && (
              <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
                <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <ShieldCheck className="h-4 w-4 text-primary" />
                  安全检测线索
                  <span className="ml-auto text-xs font-normal text-slate-400">不计入步骤分</span>
                </div>
                {(() => {
                  const safety = safetyAnalysis as {
                    gloveDetection?: { detected?: boolean; coverage?: number };
                    beverageCount?: number;
                    postureRisk?: { count?: number };
                    behaviorAlerts?: { time: number; label?: string; behavior?: string }[];
                  };
                  return (
                    <div className="mt-2.5 space-y-1.5 text-xs text-slate-600">
                      {safety.gloveDetection && (
                        <div className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-1.5">
                          <span>防护手套</span>
                          <span className="font-medium text-slate-800">
                            {safety.gloveDetection.detected
                              ? `已检测（覆盖 ${safety.gloveDetection.coverage ?? 0}%）`
                              : '未检测到，建议回看确认'}
                          </span>
                        </div>
                      )}
                      <div className="grid grid-cols-2 gap-2">
                        <div className="rounded-lg bg-slate-50 px-3 py-1.5">
                          <span className="text-slate-500">饮料物品</span>
                          <p className="font-semibold tabular-nums text-slate-800">{safety.beverageCount ?? 0} 次</p>
                        </div>
                        <div className="rounded-lg bg-slate-50 px-3 py-1.5">
                          <span className="text-slate-500">姿态风险候选</span>
                          <p className="font-semibold tabular-nums text-slate-800">{safety.postureRisk?.count ?? 0} 次</p>
                        </div>
                      </div>
                      {safety.behaviorAlerts && safety.behaviorAlerts.length > 0 && (
                        <div className="space-y-1 pt-1">
                          {safety.behaviorAlerts.map((alert, index) => (
                            <p key={index} className="rounded bg-amber-50 px-2.5 py-1 text-amber-800">
                              {alert.time} 秒：{alert.label || alert.behavior}
                            </p>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })()}
              </section>
            )}
          </div>
        )}

        {/* Step Scoring Cards */}
        <section className="space-y-3" aria-label="实验逐步得分">
          {evaluation.steps.map((step, index) => {
            const tone = stepVisualTone(step);
            const pct = step.score !== null && step.maxScore > 0 ? Math.max(0, Math.min(100, (step.score / step.maxScore) * 100)) : 0;
            const isOpen = !!expandedSteps[step.id];

            return (
              <article
                key={step.id}
                className="relative overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs transition-shadow hover:shadow-sm"
              >
                {/* Left Status Accent Bar */}
                <div className={`absolute inset-y-0 left-0 w-1 ${tone.accent}`} />

                <div className="p-4 pl-5">
                  {/* Step Header */}
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex min-w-0 items-start gap-2.5">
                      <span
                        className={`mt-0.5 inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-xs font-semibold tabular-nums ${tone.numBg}`}
                      >
                        {index + 1}
                      </span>
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <h4 className="text-sm font-semibold text-slate-900">{step.name}</h4>
                          <span
                            className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${tone.pill}`}
                          >
                            {tone.icon === 'full' && <CheckCircle2 className="h-3 w-3" />}
                            {tone.icon === 'zero' && <AlertCircle className="h-3 w-3" />}
                            {tone.icon === 'reviewed' && <PenLine className="h-3 w-3" />}
                            {tone.label}
                          </span>
                        </div>
                        <p className="mt-1 text-xs leading-relaxed text-slate-600">{!legacy && step.status === 'reviewed' && '模型原判说明：'}{step.reason}</p>
                        {step.qualityProxy?.summary && (
                          <p className="mt-1 text-[11px] leading-relaxed text-sky-700">
                            画面质量代理：{step.qualityProxy.summary}
                          </p>
                        )}
                        {step.heuristicOnly && (
                          <p className="mt-0.5 text-[11px] text-slate-400">
                            该项基于动作线索自动估算
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="shrink-0 text-right">
                      <div className="flex items-baseline justify-end gap-0.5">
                        <span className={`text-xl font-bold tabular-nums ${tone.scoreClass}`}>
                          {step.score ?? '—'}
                        </span>
                        <span className="text-xs text-slate-400">/ {step.maxScore} 分</span>
                      </div>
                    </div>
                  </div>

                  {/* Mini Progress Bar */}
                  <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${tone.progress}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>

                  {/* Evidence Clips */}
                  {step.evidence.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {step.evidence.map((evidence) => {
                        const dur = Math.max(0, evidence.end - evidence.start);
                        const isActive = activeClipId === evidence.id;
                        return (
                          <button
                            key={evidence.id}
                            type="button"
                            onClick={() => replay(evidence, `步骤 ${index + 1}`)}
                            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                              isActive
                                ? 'border-primary bg-primary text-primary-foreground shadow-xs'
                                : 'border-slate-200 bg-slate-50/80 text-slate-700 hover:border-primary/40 hover:bg-primary/5 hover:text-primary'
                            }`}
                          >
                            <Play className="h-3 w-3 fill-current" />
                            <span className="tabular-nums">
                              {evidence.start.toFixed(1)}–{evidence.end.toFixed(1)}s
                            </span>
                            <span
                              className={`rounded px-1 py-0.2 text-[10px] tabular-nums ${
                                isActive ? 'bg-white/20 text-white' : 'bg-slate-200/70 text-slate-500'
                              }`}
                            >
                              {dur.toFixed(1)}s
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  )}

                  {/* Clean Toggle for Manual Score Override */}
                  <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5">
                    <button
                      type="button"
                      aria-expanded={isOpen}
                      onClick={() => toggleStepEdit(step.id)}
                      className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-500 transition-colors hover:text-primary"
                    >
                      <PenLine className="h-3.5 w-3.5" />
                      修改这一步的分数（可选）
                      <ChevronDown
                        className={`h-3.5 w-3.5 transition-transform duration-200 ${isOpen ? 'rotate-180' : ''}`}
                      />
                    </button>
                    {step.reviewComment && !isOpen && (
                      <span className="truncate text-xs text-slate-400 max-w-[200px]">
                        备注：{step.reviewComment}
                      </span>
                    )}
                  </div>
                </div>

                {/* Collapsible Teacher Override Drawer */}
                {isOpen && (
                  <div className="border-t border-slate-100 bg-slate-50/80 px-5 py-3.5">
                    {step.qualityChecks.length > 0 && (
                      <div className="mb-3">
                        <p className="mb-1.5 text-xs font-medium text-slate-600">评分细则参考</p>
                        <ul className="space-y-1 text-xs text-slate-600">
                          {step.qualityChecks.map((check) => (
                            <li key={check} className="flex items-start gap-1.5">
                              <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-slate-400" />
                              <span>{check}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    <div className="grid gap-3 sm:grid-cols-[140px_1fr]">
                      <div>
                        <label htmlFor={`score-${step.id}`} className="mb-1 block text-xs font-medium text-slate-700">
                          手动分数（满分 {step.maxScore}）
                        </label>
                        <Input
                          id={`score-${step.id}`}
                          disabled={saving}
                          type="number"
                          min={0}
                          max={step.maxScore}
                          step="0.01"
                          placeholder="不计分"
                          className="h-9 bg-white text-sm tabular-nums"
                          value={draft[step.id].score}
                          onChange={(event) => {
                            setDraft((prior) => ({
                              ...prior,
                              [step.id]: { ...prior[step.id], score: event.target.value },
                            }));
                            setSaved(false);
                          }}
                        />
                      </div>
                      <div>
                        <label htmlFor={`comment-${step.id}`} className="mb-1 block text-xs font-medium text-slate-700">
                          改分说明（选填）
                        </label>
                        <Textarea
                          id={`comment-${step.id}`}
                          disabled={saving}
                          maxLength={2000}
                          rows={2}
                          placeholder="记录扣分原因或复核意见"
                          className="min-h-[36px] bg-white text-sm"
                          value={draft[step.id].comment}
                          onChange={(event) => {
                            setDraft((prior) => ({
                              ...prior,
                              [step.id]: { ...prior[step.id], comment: event.target.value },
                            }));
                            setSaved(false);
                          }}
                        />
                      </div>
                    </div>
                  </div>
                )}
              </article>
            );
          })}

          {/* Render unexpected observations & safety analysis here when videoUrl is unavailable */}
          {!videoUrl && evaluation.unexpectedObservations.length > 0 && (
            <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <h4 className="text-sm font-semibold text-slate-900">其他识别动作（不计分）</h4>
              <p className="mt-0.5 text-xs text-slate-500">检测到但不属于当前实验评分步骤的动作片段。</p>
              <div className="mt-2.5 flex flex-wrap gap-1.5">
                {evaluation.unexpectedObservations.map((evidence) => (
                  <span
                    key={evidence.id}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-xs text-slate-600"
                  >
                    {EXPERIMENT_ACTION_LABELS[evidence.label] || evidence.label} · {formatTime(evidence.start)}
                  </span>
                ))}
              </div>
            </section>
          )}

          {!videoUrl && safetyAnalysis && (
            <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <ShieldCheck className="h-4 w-4 text-primary" />
                安全检测线索
                <span className="ml-auto text-xs font-normal text-slate-400">不计入步骤分</span>
              </div>
              {(() => {
                const safety = safetyAnalysis as {
                  gloveDetection?: { detected?: boolean; coverage?: number };
                  beverageCount?: number;
                  postureRisk?: { count?: number };
                  behaviorAlerts?: { time: number; label?: string; behavior?: string }[];
                };
                return (
                  <div className="mt-2.5 space-y-1.5 text-xs text-slate-600">
                    {safety.gloveDetection && (
                      <div className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-1.5">
                        <span>防护手套</span>
                        <span className="font-medium text-slate-800">
                          {safety.gloveDetection.detected
                            ? `已检测（覆盖 ${safety.gloveDetection.coverage ?? 0}%）`
                            : '未检测到，建议回看确认'}
                        </span>
                      </div>
                    )}
                    <div className="grid grid-cols-2 gap-2">
                      <div className="rounded-lg bg-slate-50 px-3 py-1.5">
                        <span className="text-slate-500">饮料物品</span>
                        <p className="font-semibold tabular-nums text-slate-800">{safety.beverageCount ?? 0} 次</p>
                      </div>
                      <div className="rounded-lg bg-slate-50 px-3 py-1.5">
                        <span className="text-slate-500">姿态风险候选</span>
                        <p className="font-semibold tabular-nums text-slate-800">{safety.postureRisk?.count ?? 0} 次</p>
                      </div>
                    </div>
                    {safety.behaviorAlerts && safety.behaviorAlerts.length > 0 && (
                      <div className="space-y-1 pt-1">
                        {safety.behaviorAlerts.map((alert, index) => (
                          <p key={index} className="rounded bg-amber-50 px-2.5 py-1 text-amber-800">
                            {alert.time} 秒：{alert.label || alert.behavior}
                          </p>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })()}
            </section>
          )}

          {/* Action Footer */}
          <section className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2.5">
                <Button disabled={saving} onClick={() => void save()} className="gap-1.5">
                  <Save className="h-4 w-4" />
                  {saving ? '保存中…' : '保存改动的分数'}
                </Button>
                <Button disabled={saving} variant="outline" onClick={onReset} className="gap-1.5 bg-white">
                  <RotateCcw className="h-4 w-4" />
                  评价另一段视频
                </Button>
              </div>
              <span className="font-mono text-[11px] text-slate-400">任务：{taskId}</span>
            </div>
            {error && (
              <p role="alert" className="mt-2.5 text-xs font-medium text-rose-600">
                {error}
              </p>
            )}
            {conflict && (
              <Button
                disabled={saving}
                variant="outline"
                size="sm"
                className="mt-2 bg-white text-xs"
                onClick={() => void reloadSaved()}
              >
                载入最新已保存分数（替换当前输入）
              </Button>
            )}
            {saved && (
              <p role="status" className="mt-2.5 inline-flex items-center gap-1 text-xs font-medium text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" />
                分数已保存。
              </p>
            )}
          </section>
        </section>
      </div>
    </div>
  );
}
