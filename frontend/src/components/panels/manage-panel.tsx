'use client';

import { useState } from 'react';
import { SUBJECT_CONFIGS, SubjectId } from '@/lib/experiment-config';
import { useCustomExperiments, CustomExperiment, CustomExperimentForm } from './custom-experiment-form';
import {
  Calendar,
  Inbox,
  Search,
  Trash2,
  Lock,
  Beaker,
  Plus,
  X,
  Pencil,
} from 'lucide-react';

/** 实验管理：创建自定义实验 + 展示预置实验（创建后可在实验分析中选用） */
export function ManagePanel({ subject }: { subject: SubjectId }) {
  const config = SUBJECT_CONFIGS[subject];
  const { experiments: customExperiments, loading, refresh } = useCustomExperiments(subject);
  const [searchQuery, setSearchQuery] = useState('');
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [editingExperiment, setEditingExperiment] = useState<CustomExperiment | null>(null);

  const handleDelete = async (exp: CustomExperiment) => {
    if (!confirm(`确定要删除自定义实验“${exp.name}”吗？`)) return;
    try {
      const { getUserId } = await import('./custom-experiment-form');
      const res = await fetch(
        `http://localhost:5001/api/experiments/custom/${exp.id}?userId=${encodeURIComponent(getUserId())}`,
        { method: 'DELETE' }
      );
      if (!res.ok) {
        const data = await res.json();
        alert(data.error || '删除失败');
        return;
      }
      refresh();
    } catch {
      alert('删除失败：后端服务未启动');
    }
  };

  const normalizedQuery = searchQuery.trim().toLowerCase();
  const filteredCustom = customExperiments.filter((exp) =>
    [exp.name, exp.description]
      .join(' ')
      .toLowerCase()
      .includes(normalizedQuery)
  );

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-3">
        <div className="relative max-w-sm flex-1">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            placeholder="搜索自定义实验名称..."
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            className="w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
          />
        </div>
        <div className="flex flex-wrap gap-2 text-sm">
          <span className="rounded-lg bg-slate-100 px-3 py-1 text-slate-600">
            预置 {config.types.length} 个
          </span>
          <span className="rounded-lg bg-purple-50 px-3 py-1 text-purple-700">
            自定义 {customExperiments.length} 个
          </span>
        </div>
      </div>

      {/* 新建/编辑自定义实验表单 */}
      {(showCreateForm || editingExperiment) && (
        <section className="animate-fade-in-up">
          <CustomExperimentForm
            subject={subject}
            initial={editingExperiment}
            onCreated={() => {
              refresh();
              setShowCreateForm(false);
              setEditingExperiment(null);
            }}
            onCancel={() => {
              setShowCreateForm(false);
              setEditingExperiment(null);
            }}
          />
        </section>
      )}

      {/* 自定义实验 */}
      <section>
        <div className="mb-3 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Beaker className="h-4 w-4 text-purple-500" />
            <h3 className="text-sm font-semibold text-slate-900">我的自定义实验</h3>
            <span className="text-xs text-slate-400">（创建后可在“实验分析”中选用）</span>
          </div>
          <button
            onClick={() => {
              setEditingExperiment(null);
              setShowCreateForm(!showCreateForm);
            }}
            className="inline-flex items-center gap-1.5 rounded-lg bg-purple-600 px-3 py-2 text-sm font-medium text-white transition-all hover:bg-purple-700"
          >
            {showCreateForm && !editingExperiment ? <X className="h-4 w-4" /> : <Plus className="h-4 w-4" />}
            {showCreateForm && !editingExperiment ? '收起表单' : '新建自定义实验'}
          </button>
        </div>

        {loading ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white py-10 text-center text-sm text-slate-400">
            加载中...
          </div>
        ) : filteredCustom.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-white py-12 text-center">
            <Inbox className="mx-auto h-10 w-10 text-slate-300" />
            <p className="mt-3 text-sm text-slate-400">
              {searchQuery
                ? '没有找到匹配的自定义实验'
                : '暂无自定义实验，去“实验分析”页点“＋ 自定义实验类型”创建'}
            </p>
          </div>
        ) : (
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
            <div className="hidden grid-cols-12 gap-3 border-b border-slate-100 bg-slate-50 px-4 py-3 text-xs font-medium text-slate-500 sm:grid">
              <div className="col-span-4">实验名称</div>
              <div className="col-span-5">步骤序列</div>
              <div className="col-span-2">创建时间</div>
              <div className="col-span-1 text-right">操作</div>
            </div>
            <div className="divide-y divide-slate-100">
              {filteredCustom.map((exp) => (
                <div
                  key={exp.id}
                  className="grid grid-cols-1 gap-3 px-4 py-4 text-sm hover:bg-slate-50/50 sm:grid-cols-12"
                >
                  <div className="sm:col-span-4">
                    <p className="font-medium text-purple-800">🔧 {exp.name}</p>
                    {exp.description && (
                      <p className="mt-0.5 line-clamp-1 text-xs text-slate-400">
                        {exp.description}
                      </p>
                    )}
                  </div>
                  <div className="sm:col-span-5">
                    {exp.steps.length > 0 ? (
                      <div className="flex flex-wrap items-center gap-1">
                        {exp.steps.slice(0, 4).map((step, index) => (
                          <span
                            key={index}
                            className="inline-flex items-center gap-1 rounded bg-purple-50 px-2 py-1 text-xs text-purple-700"
                            title={step.actionType}
                          >
                            <span className="text-purple-400">{index + 1}.</span>
                            {step.name}
                          </span>
                        ))}
                        {exp.steps.length > 4 && (
                          <span className="rounded bg-slate-100 px-2 py-1 text-xs text-slate-400">
                            +{exp.steps.length - 4}
                          </span>
                        )}
                      </div>
                    ) : (
                      <span className="text-xs text-orange-500">未配置步骤</span>
                    )}
                  </div>
                  <div className="flex items-center gap-1 text-xs text-slate-400 sm:col-span-2">
                    <Calendar className="h-3 w-3" />
                    {exp.createdAt?.slice(0, 16) || '—'}
                  </div>
                  <div className="flex items-center gap-1 sm:col-span-1 sm:justify-end">
                    <button
                      onClick={() => {
                        setShowCreateForm(false);
                        setEditingExperiment(exp);
                      }}
                      className="rounded p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
                      title="编辑自定义实验"
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                    <button
                      onClick={() => handleDelete(exp)}
                      className="rounded p-1.5 text-slate-400 hover:bg-red-50 hover:text-red-500"
                      title="删除自定义实验"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* 预置实验（只读） */}
      <section>
        <div className="mb-3 flex items-center gap-2">
          <Lock className="h-4 w-4 text-slate-400" />
          <h3 className="text-sm font-semibold text-slate-900">预置实验类型</h3>
          <span className="text-xs text-slate-400">（系统内置，不可修改）</span>
        </div>
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
          <div className="hidden grid-cols-12 gap-3 border-b border-slate-100 bg-slate-50 px-4 py-3 text-xs font-medium text-slate-500 sm:grid">
            <div className="col-span-4">实验名称</div>
            <div className="col-span-6">关键步骤</div>
            <div className="col-span-2">步骤数</div>
          </div>
          <div className="divide-y divide-slate-100">
            {config.types.map((type) => (
              <div
                key={type.id}
                className="grid grid-cols-1 gap-3 px-4 py-4 text-sm hover:bg-slate-50/50 sm:grid-cols-12"
              >
                <div className="sm:col-span-4">
                  <p className="font-medium text-slate-900">{type.name}</p>
                  <p className="mt-0.5 line-clamp-1 text-xs text-slate-400">
                    {type.description}
                  </p>
                </div>
                <div className="sm:col-span-6">
                  <div className="flex flex-wrap items-center gap-1">
                    {type.keySteps.slice(0, 4).map((step, i) => (
                      <span
                        key={i}
                        className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-1 text-xs text-slate-600"
                      >
                        <span className="text-slate-400">{i + 1}.</span>
                        {step}
                      </span>
                    ))}
                    {type.keySteps.length > 4 && (
                      <span className="rounded bg-slate-100 px-2 py-1 text-xs text-slate-400">
                        +{type.keySteps.length - 4}
                      </span>
                    )}
                  </div>
                </div>
                <div className="flex items-center text-xs text-slate-500 sm:col-span-2">
                  {type.keySteps.length} 个步骤
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
