'use client';

import { useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Checkbox } from '@/components/ui/checkbox';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import { EXPERIMENT_ACTION_LABELS, uploadedVideoPlaybackUrl, type ExperimentEvaluation, type ExperimentEvidence } from '@/lib/experiment-evaluation';

const STATUS: Record<string, string> = {
  observed_candidate: '有相关视频证据 · 待复核', unobserved: '未观察到 · 待复核',
  manual_review: '需人工判断', reviewed: '教师已评分',
};

export function ExperimentEvaluationView({ evaluation, revision, taskId, videoUrl, onSaved, onReset, safetyAnalysis }: {
  evaluation: ExperimentEvaluation; revision: number; taskId: string; videoUrl: string | null;
  onSaved: (value: ExperimentEvaluation, revision: number) => void; onReset: () => void;
  safetyAnalysis?: Record<string, unknown> | null;
}) {
  const player = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);
  const [draft, setDraft] = useState(() => Object.fromEntries(evaluation.steps.map((step) => [
    step.id, { score: step.score === null ? '' : String(step.score), comment: step.reviewComment || '' },
  ])));
  const [confirmedRubric, setConfirmedRubric] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const [conflict, setConflict] = useState(false);

  function replay(evidence: ExperimentEvidence) {
    if (!player.current) return;
    stopAt.current = evidence.end;
    player.current.currentTime = evidence.start;
    player.current.scrollIntoView({ behavior: 'smooth', block: 'center' });
    void player.current.play().catch(() => { /* Native playback controls remain available. */ });
  }

  async function save() {
    setError(null);
    setSaved(false);
    const reviews = evaluation.steps.map((step) => ({ stepId: step.id,
      score: draft[step.id].score.trim() === '' ? null : Number(draft[step.id].score),
      comment: draft[step.id].comment,
    }));
    if (reviews.some((review, index) => review.score !== null && (
      !Number.isFinite(review.score) || review.score < 0 || review.score > evaluation.steps[index].maxScore
    ))) {
      setError('请检查逐步分数：不能超出该步骤满分。');
      return;
    }
    setSaving(true);
    try {
      const response = await fetch(`/api/analysis-tasks/${taskId}`, { method: 'POST',
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ revision, steps: reviews }) });
      const data = await response.json() as { error?: string; evaluation?: ExperimentEvaluation; revision?: number };
      if (response.status === 409) setConflict(true);
      if (!response.ok || !data.evaluation || data.revision === undefined) throw new Error(data.error || '保存失败');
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
      const data = await response.json() as { error?: string; result?: { experimentEvaluation?: ExperimentEvaluation; reviewRevision?: number } };
      const latest = data.result?.experimentEvaluation;
      if (!response.ok || !latest) throw new Error(data.error || '读取已保存评分失败');
      setDraft(Object.fromEntries(latest.steps.map((step) => [step.id, {
        score: step.score === null ? '' : String(step.score), comment: step.reviewComment || '',
      }])));
      onSaved(latest, data.result?.reviewRevision ?? 0);
      setConflict(false); setError(null); setSaved(false);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '读取失败');
    } finally {
      setSaving(false);
    }
  }

  return <div className="space-y-5">
    <section className="rounded-xl border bg-white p-5">
      <div className="flex items-start justify-between gap-4">
        <div><h3 className="text-lg font-semibold">{evaluation.experimentName} · 步骤评价</h3>
          <p className="mt-2 text-sm text-slate-600">已复核评分项 {evaluation.reviewedMaxPoints}/100 分，待复核 {evaluation.pendingPoints} 分。</p>
          <p className="mt-1 text-sm text-slate-600">动作候选帮助定位证据；逐步得分由教师依据本实验标准确认。</p>
        </div>
        <div className="text-right"><div className="text-3xl font-semibold text-primary">{evaluation.overallScore ?? '待评分'}</div>
          <p className="mt-1 text-xs text-slate-500">{evaluation.overallScore === null ? '全部步骤复核后汇总总分' : '教师复核总分 / 100'}</p>
        </div>
      </div>
      {evaluation.modelInfo?.error && <p role="alert" className="mt-3 text-sm text-orange-700">动作识别暂不可用，下面保留本实验的评分项，请回看视频评分。</p>}
      {!evaluation.inferenceSupported && <p className="mt-3 text-sm text-orange-700">当前动作候选尚未覆盖此实验，以下步骤由教师结合视频评价。</p>}
    </section>

    {videoUrl && <section className="rounded-xl border bg-white p-5">
      <h4 className="mb-3 font-medium">实验视频与步骤证据</h4>
      <video ref={player} src={uploadedVideoPlaybackUrl(videoUrl)} controls preload="metadata" className="max-h-96 w-full rounded-lg bg-black"
        onTimeUpdate={() => {
          if (stopAt.current !== null && player.current && player.current.currentTime >= stopAt.current) {
            player.current.pause(); stopAt.current = null;
          }
        }} />
      <p className="mt-2 text-xs text-slate-500">点击步骤下的时间片段回看；未观察到不能直接判定未完成。</p>
    </section>}

    {evaluation.orderWarnings.length > 0 && <section className="rounded-xl border border-orange-200 bg-orange-50 p-4">
      <h4 className="font-medium">步骤顺序待核对</h4>
      {evaluation.orderWarnings.map((warning, index) => <p key={index} className="mt-2 text-sm">{warning}</p>)}
    </section>}

    <section className="space-y-3" aria-label="实验逐步评分">
      {evaluation.steps.map((step, index) => <article key={step.id} className="rounded-xl border bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h4 className="font-medium">{index + 1}. {step.name} <span className="text-sm text-slate-500">满分 {step.maxScore} 分</span></h4>
          <span className="text-xs text-slate-600">{STATUS[step.status] || '待复核'}</span>
        </div>
        <p className="mt-2 text-sm text-slate-600">{step.reason}</p>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
          {step.qualityChecks.map((check) => <li key={check}>{check}</li>)}
        </ul>
        {step.evidence.length > 0 && <div className="mt-3 flex flex-wrap gap-2">
          {step.evidence.map((evidence) => <Button key={evidence.id} type="button" variant="outline" size="sm" onClick={() => replay(evidence)}>
            回看 {evidence.start.toFixed(1)}–{evidence.end.toFixed(1)} 秒
          </Button>)}
        </div>}
        <div className="mt-4 grid gap-3 sm:grid-cols-[150px_1fr]">
          <div><label htmlFor={`score-${step.id}`} className="text-sm">教师评分</label>
            <Input id={`score-${step.id}`} disabled={saving} type="number" min={0} max={step.maxScore} step="0.01" placeholder="待复核" value={draft[step.id].score}
              onChange={(event) => { setDraft((prior) => ({ ...prior, [step.id]: { ...prior[step.id], score: event.target.value } })); setSaved(false); }} />
          </div>
          <div><label htmlFor={`comment-${step.id}`} className="text-sm">评分依据 / 待核对内容</label>
            <Textarea id={`comment-${step.id}`} disabled={saving} maxLength={2000} placeholder="结合视频记录评分依据" value={draft[step.id].comment}
              onChange={(event) => { setDraft((prior) => ({ ...prior, [step.id]: { ...prior[step.id], comment: event.target.value } })); setSaved(false); }} />
          </div>
        </div>
      </article>)}
    </section>

    {evaluation.unexpectedObservations.length > 0 && <section className="rounded-xl border bg-white p-5">
      <h4 className="font-medium">与当前步骤暂未对应的动作候选</h4>
      <p className="mt-1 text-sm text-slate-600">请核对是否属于额外操作、模型误识别或评分表遗漏，不自动扣分。</p>
      <div className="mt-2 flex flex-wrap gap-2">{evaluation.unexpectedObservations.map((evidence) => <Button key={evidence.id} size="sm" variant="outline" onClick={() => replay(evidence)}>
        {EXPERIMENT_ACTION_LABELS[evidence.label] || evidence.label} · {evidence.start.toFixed(1)} 秒
      </Button>)}</div>
    </section>}

    {safetyAnalysis && <section className="rounded-xl border bg-white p-5">
      <h4 className="font-medium">安全检测线索</h4>
      <p className="mt-2 text-sm text-slate-600">以下线索供教师结合本次实验要求复核，不自动计入步骤得分。</p>
      {(() => {
        const safety = safetyAnalysis as {
          gloveDetection?: { detected?: boolean; coverage?: number };
          beverageCount?: number; postureRisk?: { count?: number };
          behaviorAlerts?: { time: number; label?: string; behavior?: string }[];
        };
        return <div className="mt-3 space-y-2 text-sm">
          {safety.gloveDetection && <p>防护手套：{safety.gloveDetection.detected ? `检测到，采样覆盖 ${safety.gloveDetection.coverage ?? 0}%` : '采样中未检测到，需回看确认'}</p>}
          <p>饮料物品检测次数：{safety.beverageCount ?? 0}；姿态风险候选次数：{safety.postureRisk?.count ?? 0}</p>
          {safety.behaviorAlerts?.map((alert, index) => <p key={index}>{alert.time} 秒：{alert.label || alert.behavior}</p>)}
        </div>;
      })()}
    </section>}

    <section className="rounded-xl border bg-slate-50 p-5">
      <p className="text-sm text-slate-600">当前步骤及权重为评分草案，请先核对是否符合本次实验要求。分数留空表示无法判断，确认未完成后可填 0 分。</p>
      <label className="mt-3 flex items-center gap-2 text-sm"><Checkbox disabled={saving} checked={confirmedRubric} onCheckedChange={(value) => setConfirmedRubric(value === true)} />
        我已核对本实验的步骤、评分项及权重
      </label>
      <div className="mt-4 flex flex-wrap gap-3"><Button disabled={!confirmedRubric || saving} onClick={() => void save()}>{saving ? '保存中…' : '保存逐步评分'}</Button>
        <Button disabled={saving} variant="outline" onClick={onReset}>评价另一段视频</Button>
      </div>
      {error && <p role="alert" className="mt-3 text-sm text-red-600">{error}</p>}
      {conflict && <Button disabled={saving} variant="outline" className="mt-2" onClick={() => void reloadSaved()}>载入最新已保存评分（替换当前输入）</Button>}
      {saved && <p role="status" className="mt-3 text-sm text-green-700">逐步评分已保存。</p>}
      <p className="mt-3 break-all text-xs text-slate-500">任务编号：{taskId}</p>
    </section>
  </div>;
}
