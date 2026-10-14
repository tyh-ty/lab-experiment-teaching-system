import Link from 'next/link';
import { SUBJECT_CONFIGS } from '@/lib/experiment-config';
import {
  Atom,
  FlaskConical,
  Microscope,
  Video,
  Camera,
  BrainCircuit,
  FileBarChart,
  ShieldCheck,
  ArrowRight,
  ScanEye,
} from 'lucide-react';

export const dynamic = 'force-static';

const iconMap = {
  Atom,
  FlaskConical,
  Microscope,
} as const;

const features = [
  {
    icon: Video,
    title: '预录制视频分析',
    desc: '上传本地预录制的实验视频，系统自动提取关键帧并分析',
  },
  {
    icon: Camera,
    title: '实时摄像头录制',
    desc: '通过摄像头实时录制实验过程，边录边分析',
  },
  {
    icon: ScanEye,
    title: '关键动作识别',
    desc: '基于深度学习模型识别实验中的关键操作步骤',
  },
  {
    icon: FileBarChart,
    title: '评分报告生成',
    desc: '自动评估操作规范性与完整性，生成详细评分报告',
  },
  {
    icon: BrainCircuit,
    title: '个性化改进建议',
    desc: '根据分析结果给出针对性的操作改进建议',
  },
  {
    icon: ShieldCheck,
    title: '实验管理',
    desc: '完整的实验记录管理，支持添加、编辑、删除实验',
  },
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 via-white to-slate-50">
      {/* Header */}
      <header className="border-b border-slate-200/80 bg-white/80 backdrop-blur-sm sticky top-0 z-50">
        <div className="mx-auto max-w-7xl px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <ScanEye className="h-5 w-5" />
            </div>
            <span className="max-w-60 text-sm font-bold leading-5 text-slate-900 tracking-tight sm:max-w-none sm:text-base">
              面向实验教学的具身感知-交互-评价系统
            </span>
          </div>
          <div className="hidden md:flex items-center gap-6 text-sm text-slate-600">
            <span className="font-medium">面向实验教学</span>
            <span className="text-slate-300">|</span>
            <span>深度学习驱动</span>
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="relative overflow-hidden">
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-primary/5 via-transparent to-transparent" />
        <div className="relative mx-auto max-w-7xl px-6 pt-20 pb-16">
          <div className="max-w-3xl">
            <div className="inline-flex items-center gap-2 rounded-full border border-primary/20 bg-primary/5 px-3 py-1 text-xs font-medium text-primary mb-6">
              <span className="h-1.5 w-1.5 rounded-full bg-primary animate-pulse-subtle" />
              AI 驱动的实验教学智能评价平台
            </div>
            <h1 className="text-4xl font-bold tracking-tight text-slate-900 sm:text-5xl leading-tight">
              基于深度学习的
              <br />
              实验操作智能识别与评价系统
            </h1>
            <p className="mt-6 text-lg leading-relaxed text-slate-600 max-w-2xl">
              本系统是一款基于深度学习的视频分析平台，专为化学、物理、生物实验操作的智能识别与评价设计。
              用户可以上传预录制的实验视频或通过摄像头实时录制实验过程，系统会自动识别实验中的关键动作，
              评估操作的规范性与完整性，并生成详细的评分报告和个性化改进建议。
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link
                href="#experiments"
                className="inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground transition-all hover:opacity-90 hover:shadow-md"
              >
                选择实验类型
                <ArrowRight className="h-4 w-4" />
              </Link>
              <a
                href="#features"
                className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-5 py-2.5 text-sm font-medium text-slate-700 transition-all hover:bg-slate-50"
              >
                了解功能
              </a>
            </div>
          </div>
        </div>
      </section>

      {/* Features */}
      <section id="features" className="mx-auto max-w-7xl px-6 py-16">
        <div className="text-center mb-12">
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">
            核心功能
          </h2>
          <p className="mt-2 text-sm text-slate-500">
            从视频采集到智能评价，覆盖实验教学全流程
          </p>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {features.map((feature, idx) => (
            <div
              key={idx}
              className="group rounded-xl border border-slate-200 bg-white p-6 transition-all hover:border-primary/30 hover:shadow-md animate-fade-in-up"
              style={{ animationDelay: `${idx * 60}ms` }}
            >
              <div className="mb-4 flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 text-primary transition-colors group-hover:bg-primary group-hover:text-primary-foreground">
                <feature.icon className="h-5 w-5" />
              </div>
              <h3 className="font-semibold text-slate-900">{feature.title}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-500">
                {feature.desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Experiment Categories */}
      <section id="experiments" className="mx-auto max-w-7xl px-6 py-16">
        <div className="text-center mb-12">
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">
            选择实验类别
          </h2>
          <p className="mt-2 text-sm text-slate-500">
            点击下方卡片进入对应学科的实验评价系统
          </p>
        </div>
        <div className="grid grid-cols-1 gap-6 md:grid-cols-3">
          {Object.values(SUBJECT_CONFIGS).map((subject, idx) => {
            const Icon = iconMap[subject.icon as keyof typeof iconMap];
            return (
              <Link
                key={subject.id}
                href={`/${subject.id}`}
                className={`group relative overflow-hidden rounded-2xl border ${subject.colorBorder} ${subject.colorBg} p-8 transition-all hover:shadow-xl hover:-translate-y-1 animate-fade-in-up`}
                style={{ animationDelay: `${idx * 100}ms` }}
              >
                <div className="absolute -right-8 -top-8 h-32 w-32 rounded-full bg-current opacity-5 transition-transform group-hover:scale-150" />
                <div className={`relative mb-6 flex h-14 w-14 items-center justify-center rounded-xl ${subject.colorText} bg-white shadow-sm`}>
                  {Icon && <Icon className="h-7 w-7" />}
                </div>
                <h3 className={`relative text-xl font-bold ${subject.colorText}`}>
                  {subject.name}
                </h3>
                <p className="relative mt-2 text-sm leading-relaxed text-slate-600">
                  {subject.description}
                </p>
                <div className="relative mt-6 flex items-center gap-1.5 text-sm font-medium text-slate-500 transition-colors group-hover:text-slate-700">
                  进入实验
                  <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-1" />
                </div>
                <div className="relative mt-4 flex flex-wrap gap-1.5">
                  {subject.types.slice(0, 3).map((type) => (
                    <span
                      key={type.id}
                      className="rounded-md bg-white/70 px-2 py-0.5 text-xs text-slate-500 border border-slate-200/60"
                    >
                      {type.name.split(' - ')[0]}
                    </span>
                  ))}
                  {subject.types.length > 3 && (
                    <span className="rounded-md bg-white/70 px-2 py-0.5 text-xs text-slate-400 border border-slate-200/60">
                      +{subject.types.length - 3}
                    </span>
                  )}
                </div>
              </Link>
            );
          })}
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl px-6 py-8 text-center text-sm text-slate-400">
          <p>面向实验教学的具身感知-交互-评价系统</p>
        </div>
      </footer>
    </div>
  );
}
