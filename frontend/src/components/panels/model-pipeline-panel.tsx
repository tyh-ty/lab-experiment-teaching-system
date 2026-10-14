'use client';

import { useEffect, useState } from 'react';
import { SUBJECT_CONFIGS, SubjectId } from '@/lib/experiment-config';
import {
  createDefaultModelRuntimeConfigs,
  MODEL_PIPELINE_SLOTS,
  ModelRuntimeConfig,
  ModelSlotId,
} from '@/lib/model-pipeline';
import {
  CheckCircle2,
  ChevronRight,
  CircleDashed,
  ClipboardCheck,
  FileJson,
  GitMerge,
  MessageSquareText,
  Save,
  ScanLine,
  Workflow,
} from 'lucide-react';

const slotIcons: Record<ModelSlotId, typeof ScanLine> = {
  'frame-perception': ScanLine,
  'action-boundary': GitMerge,
  'interaction-feedback': MessageSquareText,
  'teaching-evaluation': ClipboardCheck,
};

function mergeStoredConfigs(
  storedValue: unknown
): Record<ModelSlotId, ModelRuntimeConfig> {
  const defaults = createDefaultModelRuntimeConfigs();
  if (!storedValue || typeof storedValue !== 'object') {
    return defaults;
  }

  const stored = storedValue as Record<string, unknown>;
  for (const slot of MODEL_PIPELINE_SLOTS) {
    const candidate = stored[slot.id];
    if (!candidate || typeof candidate !== 'object') continue;

    const values = candidate as Record<string, unknown>;
    defaults[slot.id] = {
      modelName:
        typeof values.modelName === 'string' ? values.modelName : '',
      endpoint:
        typeof values.endpoint === 'string'
          ? values.endpoint
          : slot.defaultEndpoint,
      enabled: values.enabled === true,
      promptReference:
        typeof values.promptReference === 'string'
          ? values.promptReference
          : defaults[slot.id].promptReference,
    };
  }

  return defaults;
}

export function ModelPipelinePanel({ subject }: { subject: SubjectId }) {
  const subjectConfig = SUBJECT_CONFIGS[subject];
  const [selectedSlotId, setSelectedSlotId] =
    useState<ModelSlotId>('frame-perception');
  const [runtimeConfigs, setRuntimeConfigs] = useState(() =>
    createDefaultModelRuntimeConfigs()
  );
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    try {
      const stored = localStorage.getItem(`model_pipeline_${subject}`);
      setRuntimeConfigs(
        stored
          ? mergeStoredConfigs(JSON.parse(stored) as unknown)
          : createDefaultModelRuntimeConfigs()
      );
    } catch {
      setRuntimeConfigs(createDefaultModelRuntimeConfigs());
    }
  }, [subject]);

  const selectedSlot =
    MODEL_PIPELINE_SLOTS.find((slot) => slot.id === selectedSlotId) ??
    MODEL_PIPELINE_SLOTS[0];
  const activeConfig = runtimeConfigs[selectedSlot.id];
  const isConfigured = Boolean(
    activeConfig.modelName.trim() && activeConfig.endpoint.trim()
  );
  const statusLabel = activeConfig.enabled
    ? '已启用'
    : isConfigured
      ? '已配置'
      : '待接入';
  const statusClass = activeConfig.enabled
    ? 'border-green-200 bg-green-50 text-green-700'
    : isConfigured
      ? 'border-blue-200 bg-blue-50 text-blue-700'
      : 'border-slate-200 bg-slate-100 text-slate-500';

  const updateActiveConfig = (
    key: keyof ModelRuntimeConfig,
    value: string | boolean
  ) => {
    setSaved(false);
    setRuntimeConfigs((previous) => ({
      ...previous,
      [selectedSlot.id]: {
        ...previous[selectedSlot.id],
        [key]: value,
      },
    }));
  };

  const handleSave = () => {
    localStorage.setItem(
      `model_pipeline_${subject}`,
      JSON.stringify(runtimeConfigs)
    );
    setSaved(true);
  };

  return (
    <div className="space-y-5">
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
              <Workflow className="h-5 w-5" />
            </div>
            <div>
              <h2 className="font-semibold text-slate-900">四模型协同流程</h2>
              <p className="mt-1 text-sm text-slate-500">
                当前学科：{subjectConfig.name}。各阶段接口与工作区已预留。
              </p>
            </div>
          </div>
          <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-500">
            流水线版本 v1
          </span>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-2 sm:grid-cols-2 xl:grid-cols-4">
          {MODEL_PIPELINE_SLOTS.map((slot, index) => {
            const SlotIcon = slotIcons[slot.id];
            const slotConfig = runtimeConfigs[slot.id];
            const isActive = selectedSlot.id === slot.id;
            return (
              <div key={slot.id} className="relative min-w-0">
                <button
                  type="button"
                  onClick={() => setSelectedSlotId(slot.id)}
                  className={`flex h-full w-full items-center gap-3 rounded-lg border p-3 text-left transition-colors ${
                    isActive
                      ? 'border-primary bg-primary/5'
                      : 'border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50'
                  }`}
                >
                  <span
                    className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg ${
                      isActive
                        ? 'bg-primary text-primary-foreground'
                        : 'bg-slate-100 text-slate-500'
                    }`}
                  >
                    <SlotIcon className="h-4.5 w-4.5" />
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block text-xs text-slate-400">
                      模型 {slot.stage}
                    </span>
                    <span className="block truncate text-sm font-medium text-slate-800">
                      {slot.shortName}
                    </span>
                  </span>
                  <span
                    className={`h-2 w-2 shrink-0 rounded-full ${
                      slotConfig.enabled
                        ? 'bg-green-500'
                        : slotConfig.modelName.trim()
                          ? 'bg-blue-500'
                          : 'bg-slate-300'
                    }`}
                  />
                </button>
                {index < MODEL_PIPELINE_SLOTS.length - 1 && (
                  <ChevronRight className="absolute -right-2.5 top-1/2 z-10 hidden h-5 w-5 -translate-y-1/2 rounded-full bg-slate-50 text-slate-300 xl:block" />
                )}
              </div>
            );
          })}
        </div>
      </section>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1.35fr)_minmax(320px,0.65fr)]">
        <section className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="flex h-7 w-7 items-center justify-center rounded-md bg-primary/10 text-xs font-bold text-primary">
                  {selectedSlot.stage}
                </span>
                <h3 className="font-semibold text-slate-900">
                  {selectedSlot.name}
                </h3>
              </div>
              <p className="mt-2 text-sm leading-6 text-slate-500">
                {selectedSlot.responsibility}
              </p>
            </div>
            <span
              className={`rounded-md border px-2.5 py-1 text-xs font-medium ${statusClass}`}
            >
              {statusLabel}
            </span>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
            <div>
              <label className="text-sm font-medium text-slate-700">
                模型标识
              </label>
              <input
                type="text"
                value={activeConfig.modelName}
                onChange={(event) =>
                  updateActiveConfig('modelName', event.target.value)
                }
                placeholder={`例如：${selectedSlot.id}-v1`}
                className="mt-1.5 w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              />
            </div>
            <div>
              <label className="text-sm font-medium text-slate-700">
                API 接口地址
              </label>
              <input
                type="text"
                value={activeConfig.endpoint}
                onChange={(event) =>
                  updateActiveConfig('endpoint', event.target.value)
                }
                className="mt-1.5 w-full rounded-lg border border-slate-200 px-3 py-2 font-mono text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              />
            </div>
          </div>

          {selectedSlot.id === 'teaching-evaluation' && (
            <div className="mt-4">
              <label className="text-sm font-medium text-slate-700">
                教学大纲 / 提示词引用
              </label>
              <textarea
                value={activeConfig.promptReference}
                onChange={(event) =>
                  updateActiveConfig('promptReference', event.target.value)
                }
                rows={3}
                placeholder="填写教学大纲名称、提示词模板 ID 或配置地址"
                className="mt-1.5 w-full resize-none rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              />
            </div>
          )}

          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
            <div>
              <p className="text-sm font-medium text-slate-700">启用此模型阶段</p>
              <p className="mt-0.5 text-xs text-slate-400">
                填写模型标识与接口地址后可启用。
              </p>
            </div>
            <button
              type="button"
              disabled={!isConfigured}
              onClick={() =>
                updateActiveConfig('enabled', !activeConfig.enabled)
              }
              className={`relative h-6 w-11 rounded-full transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                activeConfig.enabled ? 'bg-primary' : 'bg-slate-300'
              }`}
              aria-label={`启用${selectedSlot.shortName}`}
            >
              <span
                className={`absolute top-0.5 h-5 w-5 rounded-full bg-white transition-transform ${
                  activeConfig.enabled ? 'translate-x-5' : 'translate-x-0.5'
                }`}
              />
            </button>
          </div>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex items-center gap-2">
            <FileJson className="h-5 w-5 text-primary" />
            <h3 className="font-semibold text-slate-900">阶段数据契约</h3>
          </div>

          <div className="mt-4">
            <p className="text-xs font-medium uppercase text-slate-400">输入</p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {selectedSlot.inputs.map((input) => (
                <span
                  key={input}
                  className="rounded-md border border-blue-100 bg-blue-50 px-2 py-1 text-xs text-blue-700"
                >
                  {input}
                </span>
              ))}
            </div>
          </div>

          <div className="mt-5">
            <p className="text-xs font-medium uppercase text-slate-400">输出</p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {selectedSlot.outputs.map((output) => (
                <span
                  key={output}
                  className="rounded-md border border-green-100 bg-green-50 px-2 py-1 text-xs text-green-700"
                >
                  {output}
                </span>
              ))}
            </div>
          </div>

          <div className="mt-5 rounded-lg bg-slate-50 p-3">
            <p className="text-xs text-slate-400">预留接口</p>
            <p className="mt-1 break-all font-mono text-xs text-slate-600">
              POST {selectedSlot.defaultEndpoint}
            </p>
          </div>
        </section>
      </div>

      <section>
        <div className="mb-3 flex items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              {selectedSlot.workspaceTitle}
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              模型接入后在以下区域展示实时数据和操作结果。
            </p>
          </div>
          <span className="inline-flex items-center gap-1.5 text-xs text-slate-400">
            <CircleDashed className="h-3.5 w-3.5" />
            界面预留
          </span>
        </div>
        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-slate-200 bg-slate-200 lg:grid-cols-12">
          {selectedSlot.workspaceZones.map((zone, index) => (
            <div
              key={zone}
              className={`flex min-h-40 flex-col items-center justify-center bg-white p-5 text-center ${
                index === 0 ? 'lg:col-span-6' : 'lg:col-span-3'
              }`}
            >
              <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 text-slate-400">
                {index + 1}
              </div>
              <p className="mt-3 text-sm font-medium text-slate-700">{zone}</p>
              <p className="mt-1 text-xs text-slate-400">等待模型数据接入</p>
            </div>
          ))}
        </div>
      </section>

      <div className="flex justify-end">
        <button
          type="button"
          onClick={handleSave}
          className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90"
        >
          {saved ? (
            <CheckCircle2 className="h-4 w-4" />
          ) : (
            <Save className="h-4 w-4" />
          )}
          {saved ? '模型编排已保存' : '保存模型编排'}
        </button>
      </div>
    </div>
  );
}
