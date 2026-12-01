'use client';

import { ReactNode, useEffect, useState } from 'react';
import { SubjectId } from '@/lib/experiment-config';
import {
  DEFAULT_SYSTEM_SETTINGS,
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
              <h3 className="font-semibold text-slate-900">动作证据筛选阈值</h3>
              <p className="mt-1 text-sm text-slate-500">
                控制预置实验自动评分时采纳动作证据的最低置信度门槛（采样帧率、时间窗口与输入分辨率由各实验对应动作模型固定管理）。
              </p>
            </div>
          </div>
          <span className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-500">
            当前学科独立保存 · 实时生效
          </span>
        </div>

        <div className="mt-6 border-t border-slate-100 pt-5">
          <ParameterField
            label="最低可用证据置信度"
            description="低于此阈值的低置信动作片段将被过滤，不参与步骤存在分、充分度与顺序判定（默认 0.30，范围 0.10–0.90；高置信可靠性门槛独立固定为 0.75）。"
          >
            <div className="flex max-w-md items-center gap-3">
              <input
                type="range"
                min="0.1"
                max="0.9"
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
                max="0.9"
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
        <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-5 w-5 text-primary" />
            <h3 className="font-semibold text-slate-900">自定义实验评分规则</h3>
          </div>
          <span className="rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-700">
            仅适用于自定义实验 · 预置实验按内置评分规程评分
          </span>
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
          <h3 className="font-semibold text-slate-900">当前生效配置摘要</h3>
        </div>
        <div className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm md:grid-cols-4">
          <SummaryItem
            label="最低可用置信度"
            value={settings.confidenceThreshold.toFixed(2)}
          />
          <SummaryItem label="最大视频大小" value={`${settings.maxVideoSize} MB`} />
          <SummaryItem
            label="自定义步骤时长"
            value={
              settings.durationMin || settings.durationMax
                ? `${settings.durationMin || 0}–${settings.durationMax || '自动'} 秒`
                : '按动作类型自动'
            }
          />
          <SummaryItem
            label="自定义手部严格度"
            value={
              settings.handStrictness === 'lenient'
                ? '宽松'
                : settings.handStrictness === 'strict'
                  ? '严格'
                  : '正常'
            }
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
