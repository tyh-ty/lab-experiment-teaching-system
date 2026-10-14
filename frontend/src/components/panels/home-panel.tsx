'use client';

import { SubjectId, SUBJECT_CONFIGS } from '@/lib/experiment-config';
import { useCustomExperiments } from './custom-experiment-form';
import {
  BadgeCheck,
  BookOpen,
  CheckCircle2,
  ClipboardCheck,
  Gauge,
  ShieldCheck,
  ArrowRight,
  ScanEye,
} from 'lucide-react';

const evaluationDimensions = [
  {
    label: '步骤完整性',
    description: '核对实验要求的关键步骤是否完整执行',
    icon: ClipboardCheck,
  },
  {
    label: '操作规范性',
    description: '评估器材使用与操作顺序是否符合规范',
    icon: BadgeCheck,
  },
  {
    label: '操作熟练度',
    description: '判断操作动作的准确性、连贯性与效率',
    icon: Gauge,
  },
  {
    label: '实验安全性',
    description: '识别防护、用电和器材使用中的安全风险',
    icon: ShieldCheck,
  },
];

interface HomePanelProps {
  subject: SubjectId;
  onStartExperiment?: (typeId: string) => void;
  onStartCustomExperiment?: (exp: { id: string; name: string; description: string; steps: { name: string; actionType: string }[] }) => void;
}

export function HomePanel({ subject, onStartExperiment, onStartCustomExperiment }: HomePanelProps) {
  const config = SUBJECT_CONFIGS[subject];
  const { experiments: customExperiments } = useCustomExperiments(subject);

  return (
    <div className="space-y-6">
      {/* Subject Overview */}
      <div className={`rounded-2xl border ${config.colorBorder} ${config.colorBg} p-6 sm:p-8`}>
        <div className="flex items-start gap-4">
          <div className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-xl ${config.colorText} bg-white shadow-sm`}>
            <BookOpen className="h-6 w-6" />
          </div>
          <div>
            <h2 className={`text-xl font-bold ${config.colorText}`}>{config.name}</h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-600 max-w-2xl">
              {config.description}
            </p>
            <div className="mt-4 flex items-center gap-2 text-sm text-slate-500">
              <CheckCircle2 className="h-4 w-4" />
              共 {config.types.length} 种预置实验 + {customExperiments.length} 个自定义实验可供评估
            </div>
          </div>
        </div>
      </div>

      {/* Available Experiment Types */}
      <div>
        <h3 className="text-sm font-semibold text-slate-900 mb-3">
          支持的实验类型
          <span className="ml-2 text-xs font-normal text-slate-400">点击卡片直接开始分析</span>
        </h3>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {config.types.map((type) => (
            <button
              key={type.id}
              onClick={() => onStartExperiment?.(type.id)}
              className="group rounded-lg border border-slate-200 bg-white p-5 text-left transition-all hover:border-slate-300 hover:shadow-sm"
            >
              <div className="flex items-center justify-between gap-2">
                <h4 className="text-sm font-medium text-slate-900">{type.name}</h4>
                <span className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-primary opacity-0 transition-opacity group-hover:opacity-100">
                  <ScanEye className="h-3.5 w-3.5" />
                  开始分析
                  <ArrowRight className="h-3.5 w-3.5" />
                </span>
              </div>
              <p className="mt-1 line-clamp-1 text-xs text-slate-500">{type.description}</p>
              <div className="mt-3 flex flex-wrap gap-1">
                {type.keySteps.slice(0, 3).map((step, i) => (
                  <span key={i} className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-500">
                    {i + 1}. {step}
                  </span>
                ))}
                {type.keySteps.length > 3 && (
                  <span className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-400">
                    +{type.keySteps.length - 3} 步
                  </span>
                )}
              </div>
            </button>
          ))}

          {/* 自定义实验卡片 */}
          {customExperiments.map((exp) => (
            <button
              key={exp.id}
              onClick={() => onStartCustomExperiment?.(exp)}
              className="group rounded-lg border border-purple-200 bg-purple-50/50 p-5 text-left transition-all hover:border-purple-400 hover:shadow-sm"
            >
              <div className="flex items-center justify-between gap-2">
                <h4 className="text-sm font-medium text-purple-800">🔧 {exp.name}</h4>
                <span className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-purple-600 opacity-0 transition-opacity group-hover:opacity-100">
                  <ScanEye className="h-3.5 w-3.5" />
                  开始分析
                  <ArrowRight className="h-3.5 w-3.5" />
                </span>
              </div>
              <p className="mt-1 line-clamp-1 text-xs text-slate-500">
                {exp.description || '自定义实验类型'}
              </p>
              <div className="mt-3 flex flex-wrap gap-1">
                {exp.steps.slice(0, 3).map((step, i) => (
                  <span key={i} className="rounded bg-purple-100 px-1.5 py-0.5 text-xs text-purple-600">
                    {i + 1}. {step.name}
                  </span>
                ))}
                {exp.steps.length > 3 && (
                  <span className="rounded bg-purple-100 px-1.5 py-0.5 text-xs text-purple-400">
                    +{exp.steps.length - 3} 步
                  </span>
                )}
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* Evaluation Dimensions */}
      <div>
        <h3 className="mb-3 text-sm font-semibold text-slate-900">实验评估维度</h3>
        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-slate-200 bg-slate-200 sm:grid-cols-2 lg:grid-cols-4">
          {evaluationDimensions.map((dimension) => {
            const Icon = dimension.icon;
            return (
              <div key={dimension.label} className="bg-white p-5">
                <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary/10 text-primary">
                  <Icon className="h-5 w-5" />
                </div>
                <h4 className="mt-3 text-sm font-medium text-slate-900">{dimension.label}</h4>
                <p className="mt-1 text-xs leading-5 text-slate-500">{dimension.description}</p>
              </div>
            );
          })}
        </div>
      </div>

    </div>
  );
}
