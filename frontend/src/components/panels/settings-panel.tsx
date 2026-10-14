'use client';

import { ReactNode, useEffect, useState } from 'react';
import { SubjectId } from '@/lib/experiment-config';
import {
  DEFAULT_SYSTEM_SETTINGS,
  INPUT_IMAGE_SIZES,
  normalizeSystemSettings,
  SystemSettings,
} from '@/lib/system-settings';
import {
  CheckCircle2,
  Cpu,
  Info,
  Save,
  SlidersHorizontal,
  Video,
} from 'lucide-react';

const hardwarePresets = [
  {
    id: 'efficient',
    label: '低配置',
    description: '优先速度与资源占用',
    values: {
      sampleFrameCount: 4,
      samplingRate: 0.5,
      segmentDuration: 15,
      confidenceThreshold: 0.8,
      inputImageSize: 320,
    },
  },
  {
    id: 'balanced',
    label: '标准',
    description: '精度与速度均衡',
    values: {
      sampleFrameCount: 6,
      samplingRate: 1,
      segmentDuration: 10,
      confidenceThreshold: 0.7,
      inputImageSize: 640,
    },
  },
  {
    id: 'accurate',
    label: '高精度',
    description: '适合高性能硬件',
    values: {
      sampleFrameCount: 12,
      samplingRate: 2,
      segmentDuration: 5,
      confidenceThreshold: 0.6,
      inputImageSize: 1024,
    },
  },
] as const;

function ParameterField({
  label,
  description,
  children,
}: {
  label: string;
  description: string;
  children: ReactNode;
}) {
  return (
    <div>
      <label className="text-sm font-medium text-slate-700">{label}</label>
      <p className="mt-0.5 min-h-5 text-xs leading-5 text-slate-500">
        {description}
      </p>
      <div className="mt-2">{children}</div>
    </div>
  );
}

export function SettingsPanel({ subject }: { subject: SubjectId }) {
  const [settings, setSettings] = useState<SystemSettings>(() => ({
    ...DEFAULT_SYSTEM_SETTINGS,
  }));
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    try {
      const stored = localStorage.getItem(`settings_${subject}`);
      setSettings(
        stored
          ? normalizeSystemSettings(JSON.parse(stored) as unknown)
          : { ...DEFAULT_SYSTEM_SETTINGS }
      );
    } catch {
      setSettings({ ...DEFAULT_SYSTEM_SETTINGS });
    }
    setSaved(false);
  }, [subject]);

  function updateSetting<K extends keyof SystemSettings>(
    key: K,
    value: SystemSettings[K]
  ) {
    setSaved(false);
    setSettings((previous) => ({ ...previous, [key]: value }));
  }

  const applyPreset = (preset: (typeof hardwarePresets)[number]) => {
    setSaved(false);
    setSettings((previous) => ({ ...previous, ...preset.values }));
  };

  const isPresetActive = (preset: (typeof hardwarePresets)[number]) =>
    Object.entries(preset.values).every(
      ([key, value]) => settings[key as keyof SystemSettings] === value
    );

  const handleSave = () => {
    const normalized = normalizeSystemSettings(settings);
    setSettings(normalized);
    localStorage.setItem(`settings_${subject}`, JSON.stringify(normalized));
    setSaved(true);
  };

  return (
    <div className="max-w-5xl space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
              <SlidersHorizontal className="h-5 w-5" />
            </div>
            <div>
              <h3 className="font-semibold text-slate-900">视频采样与推理参数</h3>
              <p className="mt-1 text-sm text-slate-500">
                根据硬件性能、视频长度和实验动作速度调整分析开销。
              </p>
            </div>
          </div>
          <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-500">
            当前学科独立保存
          </span>
        </div>

        <div className="mt-5">
          <p className="text-xs font-medium text-slate-500">硬件预设</p>
          <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-3">
            {hardwarePresets.map((preset) => {
              const isActive = isPresetActive(preset);
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset)}
                  className={`rounded-lg border px-3 py-2.5 text-left transition-colors ${
                    isActive
                      ? 'border-primary bg-primary/5 text-primary'
                      : 'border-slate-200 text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                  }`}
                >
                  <span className="block text-sm font-medium">{preset.label}</span>
                  <span className="mt-0.5 block text-xs text-slate-500">
                    {preset.description}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="mt-6 grid grid-cols-1 gap-x-6 gap-y-5 border-t border-slate-100 pt-5 md:grid-cols-2">
          <ParameterField
            label="视频采样帧数"
            description="用于关键帧展示和模型感知的代表帧数量，范围 1–60。"
          >
            <div className="relative">
              <input
                type="number"
                min="1"
                max="60"
                step="1"
                value={settings.sampleFrameCount}
                onChange={(event) =>
                  updateSetting('sampleFrameCount', Number(event.target.value))
                }
                className="w-full rounded-lg border border-slate-200 px-3 py-2 pr-14 text-sm tabular-nums focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              />
              <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400">
                帧
              </span>
            </div>
          </ParameterField>

          <ParameterField
            label="采样率"
            description="控制视频送入分析模型的帧频，范围 0.1–10 FPS。"
          >
            <div className="relative">
              <input
                type="number"
                min="0.1"
                max="10"
                step="0.1"
                value={settings.samplingRate}
                onChange={(event) =>
                  updateSetting('samplingRate', Number(event.target.value))
                }
                className="w-full rounded-lg border border-slate-200 px-3 py-2 pr-14 text-sm tabular-nums focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              />
              <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400">
                FPS
              </span>
            </div>
          </ParameterField>

          <ParameterField
            label="片段持续时间"
            description="模型 2 合并动作和判断步骤边界时采用的时间窗口，范围 1–120 秒。"
          >
            <div className="relative">
              <input
                type="number"
                min="1"
                max="120"
                step="1"
                value={settings.segmentDuration}
                onChange={(event) =>
                  updateSetting('segmentDuration', Number(event.target.value))
                }
                className="w-full rounded-lg border border-slate-200 px-3 py-2 pr-14 text-sm tabular-nums focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              />
              <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400">
                秒
              </span>
            </div>
          </ParameterField>

          <ParameterField
            label="输入图像大小"
            description="模型 1 的目标推理分辨率，尺寸越大精度和硬件开销越高。"
          >
            <select
              value={settings.inputImageSize}
              onChange={(event) =>
                updateSetting('inputImageSize', Number(event.target.value))
              }
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
            >
              {INPUT_IMAGE_SIZES.map((size) => (
                <option key={size} value={size}>
                  {size} × {size}
                </option>
              ))}
            </select>
          </ParameterField>

          <ParameterField
            label="置信度阈值"
            description="低于阈值的动作判断不会进入后续步骤合并，范围 0.10–0.99。"
          >
            <div className="flex items-center gap-3">
              <input
                type="range"
                min="0.1"
                max="0.99"
                step="0.01"
                value={settings.confidenceThreshold}
                onChange={(event) =>
                  updateSetting(
                    'confidenceThreshold',
                    Number(event.target.value)
                  )
                }
                className="min-w-0 flex-1 accent-primary"
              />
              <input
                type="number"
                min="0.1"
                max="0.99"
                step="0.01"
                value={settings.confidenceThreshold}
                onChange={(event) =>
                  updateSetting(
                    'confidenceThreshold',
                    Number(event.target.value)
                  )
                }
                className="w-24 rounded-lg border border-slate-200 px-3 py-2 text-sm tabular-nums focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
              />
            </div>
          </ParameterField>

          <ParameterField
            label="分析灵敏度"
            description="控制动作识别和问题判定的严格程度。"
          >
            <div className="grid grid-cols-3 gap-2">
              {[
                { value: 'lenient', label: '宽松' },
                { value: 'standard', label: '标准' },
                { value: 'strict', label: '严格' },
              ].map((option) => (
                <button
                  key={option.value}
                  type="button"
                  onClick={() =>
                    updateSetting(
                      'modelSensitivity',
                      option.value as SystemSettings['modelSensitivity']
                    )
                  }
                  className={`rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                    settings.modelSensitivity === option.value
                      ? 'border-primary bg-primary/5 text-primary'
                      : 'border-slate-200 text-slate-600 hover:border-slate-300'
                  }`}
                >
                  {option.label}
                </button>
              ))}
            </div>
          </ParameterField>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="mb-5 flex items-center gap-2">
          <Video className="h-5 w-5 text-primary" />
          <h3 className="font-semibold text-slate-900">视频采集设置</h3>
        </div>
        <div className="space-y-5">
          <ParameterField
            label="最大视频大小"
            description="上传前在浏览器进行大小校验，服务端上限为 1 GB。"
          >
            <div className="relative max-w-xs">
              <input
                type="number"
                value={settings.maxVideoSize}
                onChange={(event) =>
                  updateSetting('maxVideoSize', Number(event.target.value))
                }
                className="w-full rounded-lg border border-slate-200 px-3 py-2 pr-14 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
                min="10"
                max="1024"
              />
              <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400">
                MB
              </span>
            </div>
          </ParameterField>

          <div className="grid grid-cols-1 gap-4 border-t border-slate-100 pt-5 md:grid-cols-3">
            <ToggleSetting
              label="显示帧缩略图"
              description="分析过程中展示模型提取的代表帧。"
              checked={settings.showFrameThumbnails}
              onChange={(checked) =>
                updateSetting('showFrameThumbnails', checked)
              }
            />
            <ToggleSetting
              label="录制时开启音频"
              description="摄像头录制时同步采集麦克风音频。"
              checked={settings.enableAudio}
              onChange={(checked) => updateSetting('enableAudio', checked)}
            />
            <ToggleSetting
              label="自动保存分析结果"
              description="分析完成后保存至实验管理记录。"
              checked={settings.autoSaveResults}
              onChange={(checked) =>
                updateSetting('autoSaveResults', checked)
              }
            />
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="mb-5 flex items-center gap-2">
          <SlidersHorizontal className="h-5 w-5 text-primary" />
          <h3 className="font-semibold text-slate-900">评分标准设置</h3>
        </div>
        <div className="space-y-5">
          <div>
            <p className="text-sm font-medium text-slate-700">步骤时长合理范围</p>
            <p className="mt-0.5 text-xs text-slate-400">
              填 0 表示按动作类型自动调整（拿取2-30s、观察5-300s、读数2-120s等）。手动设置可覆盖自动标准。
            </p>
            <div className="mt-3 flex items-center gap-3">
              <div className="relative">
                <input
                  type="number"
                  value={settings.durationMin}
                  onChange={(e) => updateSetting('durationMin', Number(e.target.value))}
                  min="0"
                  max="600"
                  className="w-24 rounded-lg border border-slate-200 px-3 py-2 pr-10 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
                />
                <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400">秒</span>
              </div>
              <span className="text-sm text-slate-400">至</span>
              <div className="relative">
                <input
                  type="number"
                  value={settings.durationMax}
                  onChange={(e) => updateSetting('durationMax', Number(e.target.value))}
                  min="0"
                  max="3600"
                  className="w-24 rounded-lg border border-slate-200 px-3 py-2 pr-10 text-sm focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
                />
                <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400">秒</span>
              </div>
            </div>
          </div>

          <div className="border-t border-slate-100 pt-5">
            <p className="text-sm font-medium text-slate-700">手部检测严格程度</p>
            <p className="mt-0.5 text-xs text-slate-400">
              步骤期望手部动作但未检测到手时的扣分力度。
            </p>
            <div className="mt-3 flex gap-2">
              {([
                { value: 'lenient', label: '宽松', desc: '不扣分（手部常被遮挡）' },
                { value: 'normal', label: '正常', desc: '扣10分（标准）' },
                { value: 'strict', label: '严格', desc: '扣20分（必须检测到手）' },
              ] as const).map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => updateSetting('handStrictness', opt.value)}
                  className={`flex-1 rounded-lg border p-3 text-left transition-all ${
                    settings.handStrictness === opt.value
                      ? 'border-primary bg-primary/5 ring-1 ring-primary'
                      : 'border-slate-200 hover:border-slate-300'
                  }`}
                >
                  <p className={`text-sm font-medium ${settings.handStrictness === opt.value ? 'text-primary' : 'text-slate-700'}`}>
                    {opt.label}
                  </p>
                  <p className="mt-0.5 text-xs text-slate-400">{opt.desc}</p>
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="mb-4 flex items-center gap-2">
          <Cpu className="h-5 w-5 text-primary" />
          <h3 className="font-semibold text-slate-900">数据管理</h3>
        </div>
        <button
          type="button"
          onClick={() => {
            if (confirm('确定要清除所有实验记录吗？此操作不可撤销。')) {
              localStorage.removeItem(`experiments_${subject}`);
              alert('实验记录已清除');
            }
          }}
          className="rounded-lg border border-red-200 bg-red-50 px-4 py-2 text-sm font-medium text-red-600 transition-colors hover:bg-red-100"
        >
          清除所有实验记录
        </button>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="mb-4 flex items-center gap-2">
          <Info className="h-5 w-5 text-primary" />
          <h3 className="font-semibold text-slate-900">当前配置摘要</h3>
        </div>
        <div className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm md:grid-cols-5">
          <SummaryItem label="采样帧数" value={`${settings.sampleFrameCount} 帧`} />
          <SummaryItem label="采样率" value={`${settings.samplingRate} FPS`} />
          <SummaryItem label="片段长度" value={`${settings.segmentDuration} 秒`} />
          <SummaryItem
            label="置信度"
            value={settings.confidenceThreshold.toFixed(2)}
          />
          <SummaryItem
            label="输入尺寸"
            value={`${settings.inputImageSize} × ${settings.inputImageSize}`}
          />
        </div>
      </section>

      <div className="flex justify-end">
        <button
          type="button"
          onClick={handleSave}
          className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground transition-all hover:opacity-90 hover:shadow-md"
        >
          {saved ? (
            <CheckCircle2 className="h-4 w-4" />
          ) : (
            <Save className="h-4 w-4" />
          )}
          {saved ? '设置已保存' : '保存设置'}
        </button>
      </div>
    </div>
  );
}

function ToggleSetting({
  label,
  description,
  checked,
  onChange,
}: {
  label: string;
  description: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <div className="flex items-start justify-between gap-3">
      <div>
        <p className="text-sm font-medium text-slate-700">{label}</p>
        <p className="mt-0.5 text-xs leading-5 text-slate-500">{description}</p>
      </div>
      <button
        type="button"
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 h-6 w-11 shrink-0 rounded-full transition-colors ${
          checked ? 'bg-primary' : 'bg-slate-300'
        }`}
        aria-label={label}
      >
        <span
          className={`absolute top-0.5 h-5 w-5 rounded-full bg-white transition-transform ${
            checked ? 'translate-x-5' : 'translate-x-0.5'
          }`}
        />
      </button>
    </div>
  );
}

function SummaryItem({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="text-xs text-slate-400">{label}</p>
      <p className="mt-1 font-medium text-slate-700 tabular-nums">{value}</p>
    </div>
  );
}
