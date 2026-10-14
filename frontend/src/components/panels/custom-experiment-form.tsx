'use client';

import { useState, useCallback, useEffect } from 'react';
import { Plus, Trash2, Loader2, X, Beaker, CheckCircle2 } from 'lucide-react';

export interface CustomStep {
  name: string;
  actionType: string;
  keywords?: string;
}

export interface CustomExperiment {
  id: string;
  name: string;
  description: string;
  steps: CustomStep[];
  createdAt: string;
}

// 动作类型词汇表（与后端 ACTION_TYPE_SIGNALS 对应）
export const ACTION_TYPES = [
  // 通用
  { value: 'grasp', label: '拿取器材', desc: '手部运动（拿/取/握）' },
  { value: 'connect', label: '连接安装', desc: '手部运动（连接/组装）' },
  { value: 'operate', label: '操作调整', desc: '手部运动（调节/操作）' },
  { value: 'pull', label: '拉压施力', desc: '手部运动（拉/压/推）' },
  { value: 'release', label: '释放物体', desc: '手离开+物体运动' },
  { value: 'observe', label: '观察静止', desc: '无手部+画面静止' },
  { value: 'record', label: '读数记录', desc: '手部存在+画面静止' },
  { value: 'repeat', label: '重复循环', desc: '循环标记（不计时长）' },
  // 化学
  { value: 'pour', label: '倾倒量取', desc: '化学：倒入/量取液体' },
  { value: 'drip', label: '滴加试剂', desc: '化学：滴定/滴加' },
  { value: 'heat', label: '加热', desc: '化学：加热/水浴（长时间）' },
  { value: 'stir', label: '搅拌', desc: '化学：搅拌混匀' },
  { value: 'filter', label: '过滤分离', desc: '化学：过滤/分离提纯' },
  { value: 'weigh', label: '称量', desc: '化学：称量/称重' },
  { value: 'wash', label: '清洗整理', desc: '化学：清洗/整理器材' },
  { value: 'mix', label: '加入混合', desc: '化学：加入试剂混合' },
  { value: 'wear', label: '穿戴防护', desc: '化学：戴手套/口罩等' },
  // 生物
  { value: 'grind', label: '研磨', desc: '生物：研磨组织' },
  { value: 'cut', label: '切片制片', desc: '生物：切片/装片' },
  { value: 'mount', label: '取镜安放', desc: '生物：取显微镜/装片' },
];

const BACKEND_URL = 'http://localhost:5001';

/** 获取/生成持久用户 ID（浏览器 localStorage），用于自定义实验的用户隔离 */
export function getUserId(): string {
  let uid = localStorage.getItem('lab_user_id');
  if (!uid) {
    uid = 'u' + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
    localStorage.setItem('lab_user_id', uid);
  }
  return uid;
}

export function useCustomExperiments(subject?: string) {
  const [experiments, setExperiments] = useState<CustomExperiment[]>([]);
  const [loading, setLoading] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams({ userId: getUserId() });
      if (subject) params.set('subject', subject);
      const res = await fetch(`${BACKEND_URL}/api/experiments/custom?${params.toString()}`);
      const data = await res.json();
      setExperiments(data.experiments || []);
    } catch {
      // 后端未启动时静默失败
    } finally {
      setLoading(false);
    }
  }, [subject]);

  useEffect(() => { refresh(); }, [refresh]);

  return { experiments, loading, refresh };
}

export function CustomExperimentForm({ subject, initial, onCreated, onCancel }: {
  subject?: string;
  initial?: CustomExperiment | null;  // 传入则进入编辑模式
  onCreated: (exp: CustomExperiment) => void;
  onCancel: () => void;
}) {
  const isEditing = Boolean(initial);
  const [name, setName] = useState(initial?.name || '');
  const [description, setDescription] = useState(initial?.description || '');
  const [steps, setSteps] = useState<CustomStep[]>(
    initial?.steps?.length
      ? initial.steps.map((s) => ({ name: s.name, actionType: s.actionType, keywords: s.keywords }))
      : [
          { name: '', actionType: 'operate' },
          { name: '', actionType: 'observe' },
        ]
  );
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const addStep = () => {
    setSteps([...steps, { name: '', actionType: 'operate' }]);
  };

  const removeStep = (idx: number) => {
    if (steps.length <= 2) return;
    setSteps(steps.filter((_, i) => i !== idx));
  };

  const updateStep = (idx: number, field: keyof CustomStep, value: string) => {
    const next = [...steps];
    next[idx] = { ...next[idx], [field]: value };
    setSteps(next);
  };

  const submit = async () => {
    setError(null);
    if (!name.trim()) { setError('请填写实验名称'); return; }
    if (steps.some(s => !s.name.trim())) { setError('请填写所有步骤名称'); return; }

    setSubmitting(true);
    try {
      const url = isEditing
        ? `${BACKEND_URL}/api/experiments/custom/${initial!.id}`
        : `${BACKEND_URL}/api/experiments/custom`;
      const res = await fetch(url, {
        method: isEditing ? 'PUT' : 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          userId: getUserId(),
          subject: subject || 'physics',
          name: name.trim(),
          description: description.trim(),
          steps: steps.map(s => ({
            name: s.name.trim(),
            actionType: s.actionType,
            keywords: s.keywords || '',
          })),
        }),
      });
      const data = await res.json();
      if (!res.ok || !data.success) {
        throw new Error(data.error || (isEditing ? '更新失败' : '创建失败'));
      }
      onCreated(data.experiment);
    } catch (err) {
      setError(err instanceof Error ? err.message : (isEditing ? '更新失败' : '创建失败'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
      <div className="flex items-center gap-2">
        <Beaker className="h-5 w-5 text-primary" />
        <h3 className="text-sm font-semibold text-slate-900">
          {isEditing ? '编辑自定义实验类型' : '创建自定义实验类型'}
        </h3>
      </div>

      <p className="text-xs text-slate-500 leading-relaxed">
        描述实验的关键步骤，系统将根据每步的动作类型（手部动作/静止状态）自动识别视频中的关键帧并打分。
      </p>

      {error && (
        <div className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-600">{error}</div>
      )}

      {/* 实验名称 */}
      <div>
        <label className="text-xs font-medium text-slate-600">实验名称 *</label>
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="如：验证牛顿第二定律"
          className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-primary focus:outline-none"
        />
      </div>

      {/* 实验描述 */}
      <div>
        <label className="text-xs font-medium text-slate-600">实验说明（可选）</label>
        <textarea
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          placeholder="简要说明这是个什么样的实验，有哪些关键动作..."
          rows={2}
          className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-primary focus:outline-none"
        />
      </div>

      {/* 步骤列表 */}
      <div>
        <label className="text-xs font-medium text-slate-600">实验步骤（按顺序填写）*</label>
        <div className="mt-2 space-y-2">
          {steps.map((step, idx) => (
            <div key={idx} className="flex items-start gap-2">
              <span className="mt-2 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-slate-100 text-xs font-medium text-slate-500">
                {idx + 1}
              </span>
              <input
                value={step.name}
                onChange={(e) => updateStep(idx, 'name', e.target.value)}
                placeholder={`步骤 ${idx + 1} 名称，如：连接电路`}
                className="flex-1 rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-primary focus:outline-none"
              />
              <select
                value={step.actionType}
                onChange={(e) => updateStep(idx, 'actionType', e.target.value)}
                title={ACTION_TYPES.find(a => a.value === step.actionType)?.desc}
                className="w-32 rounded-lg border border-slate-200 px-2 py-2 text-xs text-slate-700 focus:border-primary focus:outline-none"
              >
                {ACTION_TYPES.map(at => (
                  <option key={at.value} value={at.value}>{at.label}</option>
                ))}
              </select>
              <button
                onClick={() => removeStep(idx)}
                disabled={steps.length <= 2}
                className="mt-1 rounded-lg p-2 text-slate-400 hover:bg-red-50 hover:text-red-500 disabled:opacity-30"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            </div>
          ))}
        </div>
        <button
          onClick={addStep}
          className="mt-2 inline-flex items-center gap-1 rounded-lg border border-dashed border-slate-300 px-3 py-1.5 text-xs text-slate-500 hover:border-primary hover:text-primary"
        >
          <Plus className="h-3.5 w-3.5" />
          添加步骤
        </button>
      </div>

      {/* 按钮 */}
      <div className="flex items-center gap-2 pt-2">
        <button
          onClick={submit}
          disabled={submitting}
          className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
        >
          {submitting ? <Loader2 className="h-4 w-4 animate-spin" /> : <CheckCircle2 className="h-4 w-4" />}
          {isEditing ? '保存修改' : '创建实验类型'}
        </button>
        <button
          onClick={onCancel}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-50"
        >
          <X className="h-4 w-4" />
          取消
        </button>
      </div>
    </div>
  );
}
