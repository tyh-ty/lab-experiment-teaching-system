'use client';

import { useState, useEffect, useMemo } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceArea,
  ReferenceLine,
} from 'recharts';
import {
  Activity,
  Clock,
  Layers,
  Meh,
} from 'lucide-react';

export interface EmotionDataPoint {
  time: number;
  formattedTime?: string;
  emotion: string;
  label: string;
  confidence: number;
  probabilities?: {
    anger?: number;
    disgust?: number;
    fear?: number;
    happiness?: number;
    neutral?: number;
    sadness?: number;
    surprise?: number;
  };
  stepIndex?: number | null;
  stepName?: string;
}

export interface StepEmotionSummary {
  stepIndex: number;
  name: string;
  startTime: number;
  endTime: number;
  sampleCount: number;
  dominant: string;
  dominantLabel: string;
  avgCalm: number;
  avgTense: number;
  avgHappy: number;
  diagnostic: string;
}

export interface EmotionAnalysisData {
  dominant?: string;
  dominantLabel?: string;
  distribution?: Record<string, number>;
  timeline?: EmotionDataPoint[];
  stepSummary?: StepEmotionSummary[];
  note?: string;
}

export interface StepItem {
  name: string;
  start?: number;
  end?: number;
  duration?: number;
  score?: number | null;
  status?: string;
}

interface EmotionTimelineChartProps {
  emotionAnalysis: EmotionAnalysisData;
  steps?: StepItem[];
}

const EMOTION_CONFIG = {
  anger: {
    label: '愤怒',
    color: '#dc2626', // 红
    emoji: '😠',
    bg: 'bg-red-50 text-red-700 border-red-200',
  },
  disgust: {
    label: '厌恶',
    color: '#84cc16', // 黄绿
    emoji: '🤢',
    bg: 'bg-lime-50 text-lime-700 border-lime-200',
  },
  fear: {
    label: '恐惧',
    color: '#ea580c', // 橙
    emoji: '😨',
    bg: 'bg-orange-50 text-orange-700 border-orange-200',
  },
  happiness: {
    label: '开心',
    color: '#16a34a', // 绿
    emoji: '😄',
    bg: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  },
  neutral: {
    label: '中性',
    color: '#2563eb', // 蓝
    emoji: '😐',
    bg: 'bg-blue-50 text-blue-700 border-blue-200',
  },
  sadness: {
    label: '悲伤',
    color: '#0ea5e9', // 天蓝
    emoji: '😢',
    bg: 'bg-sky-50 text-sky-700 border-sky-200',
  },
  surprise: {
    label: '惊讶',
    color: '#9333ea', // 紫
    emoji: '😲',
    bg: 'bg-purple-50 text-purple-700 border-purple-200',
  },
  uncertain: {
    label: '表情不确定',
    color: '#64748b',
    emoji: '•',
    bg: 'bg-slate-50 text-slate-700 border-slate-200',
  },
} as const;

const PLOTTED_EMOTIONS = ['neutral', 'happiness', 'surprise', 'fear', 'anger', 'sadness', 'disgust'] as const;

export function EmotionTimelineChart({
  emotionAnalysis,
  steps = [],
}: EmotionTimelineChartProps) {
  const [isMounted, setIsMounted] = useState(false);
  const [activeTab, setActiveTab] = useState<'chart' | 'steps'>('chart');
  const [visibleLines, setVisibleLines] = useState<Record<string, boolean>>({
    neutral: true,
    happiness: true,
    surprise: true,
    fear: false,
    anger: false,
    sadness: false,
    disgust: false,
  });

  useEffect(() => {
    setIsMounted(true);
  }, []);

  // 格式化图表折线数据
  const chartData = useMemo(() => {
    const rawList = emotionAnalysis?.timeline || [];
    if (rawList.length === 0) return [];

    return rawList.map((pt) => {
      const probs = pt.probabilities || {};
      const pct = (key: keyof NonNullable<EmotionDataPoint['probabilities']>) => {
        const raw = probs[key];
        if (typeof raw === 'number' && Number.isFinite(raw)) {
          return Math.round(raw * 100);
        }
        if (pt.emotion === key && typeof pt.confidence === 'number' && Number.isFinite(pt.confidence)) {
          return Math.round(pt.confidence * 100);
        }
        return 0;
      };

      return {
        time: pt.time,
        formattedTime: pt.formattedTime || `${Math.floor(pt.time / 60)}:${String(Math.floor(pt.time % 60)).padStart(2, '0')}`,
        stepName: pt.stepName || '实验操作中',
        stepIndex: pt.stepIndex,
        dominant: pt.emotion,
        dominantLabel: pt.label || pt.emotion,
        anger: pct('anger'),
        disgust: pct('disgust'),
        fear: pct('fear'),
        happiness: pct('happiness'),
        neutral: pct('neutral'),
        sadness: pct('sadness'),
        surprise: pct('surprise'),
      };
    });
  }, [emotionAnalysis]);

  // 计算可用于 ReferenceArea 的有效步骤区间
  const validStepZones = useMemo(() => {
    return (steps || [])
      .filter((s) => typeof s.start === 'number' && typeof s.end === 'number' && (s.end as number) > (s.start as number))
      .map((s, idx) => ({
        index: idx + 1,
        name: s.name,
        start: s.start as number,
        end: s.end as number,
        bgFill: idx % 2 === 0 ? '#f8fafc' : '#f1f5f9',
      }));
  }, [steps]);

  const toggleLine = (key: string) => {
    setVisibleLines((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const totalFrames = Object.values(emotionAnalysis?.distribution || {}).reduce((a, b) => a + b, 0) || 1;
  const domConfig = EMOTION_CONFIG[emotionAnalysis?.dominant as keyof typeof EMOTION_CONFIG] || EMOTION_CONFIG.uncertain;

  if (!isMounted) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="h-64 flex items-center justify-center text-sm text-slate-400">
          加载情绪时序图表...
        </div>
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-5">
      {/* 顶部标题与主要情绪概述 */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-slate-100 pb-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-50 text-blue-600">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <h4 className="text-base font-semibold text-slate-900 flex items-center gap-2">
              实验步骤情绪与专注度变化曲线
              <span className="text-xs font-normal text-slate-400">
                ({chartData.length} 个时序采样点)
              </span>
            </h4>
            <p className="text-xs text-slate-500">
              结合多帧表情概率与实验步骤，辅助观察可见面部动作变化
            </p>
          </div>
        </div>

        {/* 主情绪标签与切换 */}
        <div className="flex items-center gap-2">
          <div className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium ${domConfig.bg}`}>
            <span className="text-base">{domConfig.emoji}</span>
            <span>主导情绪：{emotionAnalysis?.dominantLabel || '平静'}</span>
          </div>

          {/* 切换折线图 / 分步卡片 */}
          <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setActiveTab('chart')}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-md transition-colors ${
                activeTab === 'chart'
                  ? 'bg-white font-medium text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              时序折线图
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('steps')}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-md transition-colors ${
                activeTab === 'steps'
                  ? 'bg-white font-medium text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              分步骤诊断
            </button>
          </div>
        </div>
      </div>

      {activeTab === 'chart' ? (
        <div className="space-y-4">
          {/* 曲线过滤器按钮组 */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-slate-400 mr-1">显示曲线:</span>
              {PLOTTED_EMOTIONS.map((key) => {
                const conf = EMOTION_CONFIG[key];
                const active = visibleLines[key];
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => toggleLine(key)}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 border transition-all ${
                      active
                        ? 'border-slate-300 bg-slate-50 text-slate-800 font-medium'
                        : 'border-slate-100 bg-white text-slate-400 opacity-60 hover:opacity-100'
                    }`}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: active ? conf.color : '#94a3b8' }}
                    />
                    <span>{conf.emoji}</span>
                    <span>{conf.label}</span>
                  </button>
                );
              })}
            </div>

            {validStepZones.length > 0 && (
              <div className="text-xs text-slate-400 flex items-center gap-1">
                <span className="inline-block w-2.5 h-2.5 rounded bg-slate-100 border border-slate-300" />
                <span>灰色区块代表各实验步骤时间段</span>
              </div>
            )}
          </div>

          {/* 折线图本体 */}
          {chartData.length > 0 ? (
            <div className="w-full h-72 pt-2">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={chartData}
                  margin={{ top: 15, right: 20, left: -10, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />

                  {/* 步骤时间背景区间 */}
                  {validStepZones.map((zone) => (
                    <ReferenceArea
                      key={zone.index}
                      x1={zone.start}
                      x2={zone.end}
                      strokeOpacity={0.1}
                      fill={zone.bgFill}
                      fillOpacity={0.6}
                    />
                  ))}

                  {/* 步骤分隔垂直线 */}
                  {validStepZones.map((zone) => (
                    <ReferenceLine
                      key={`line-${zone.index}`}
                      x={zone.start}
                      stroke="#cbd5e1"
                      strokeDasharray="2 2"
                      label={{
                        value: `第${zone.index}步`,
                        position: 'insideTopLeft',
                        fill: '#94a3b8',
                        fontSize: 10,
                      }}
                    />
                  ))}

                  <XAxis
                    dataKey="time"
                    type="number"
                    domain={['dataMin', 'dataMax']}
                    tickFormatter={(val) => `${Number(val).toFixed(0)}s`}
                    tick={{ fontSize: 11, fill: '#64748b' }}
                    axisLine={{ stroke: '#e2e8f0' }}
                    tickLine={{ stroke: '#e2e8f0' }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(val) => `${val}%`}
                    tick={{ fontSize: 11, fill: '#64748b' }}
                    axisLine={{ stroke: '#e2e8f0' }}
                    tickLine={{ stroke: '#e2e8f0' }}
                  />

                  <Tooltip content={<CustomTooltip />} />

                  {visibleLines.neutral && (
                    <Line
                      type="monotone"
                      dataKey="neutral"
                      name="中性"
                      stroke={EMOTION_CONFIG.neutral.color}
                      strokeWidth={2.5}
                      dot={{ r: 2.5, fill: EMOTION_CONFIG.neutral.color }}
                      activeDot={{ r: 5 }}
                    />
                  )}
                  {visibleLines.happiness && (
                    <Line
                      type="monotone"
                      dataKey="happiness"
                      name="开心"
                      stroke={EMOTION_CONFIG.happiness.color}
                      strokeWidth={2}
                      dot={{ r: 2, fill: EMOTION_CONFIG.happiness.color }}
                      activeDot={{ r: 5 }}
                    />
                  )}
                  {visibleLines.surprise && (
                    <Line
                      type="monotone"
                      dataKey="surprise"
                      name="惊讶"
                      stroke={EMOTION_CONFIG.surprise.color}
                      strokeWidth={2}
                      dot={{ r: 2, fill: EMOTION_CONFIG.surprise.color }}
                      activeDot={{ r: 5 }}
                    />
                  )}
                  {visibleLines.fear && (
                    <Line
                      type="monotone"
                      dataKey="fear"
                      name="恐惧"
                      stroke={EMOTION_CONFIG.fear.color}
                      strokeWidth={1.5}
                      strokeDasharray="4 2"
                      dot={false}
                    />
                  )}
                  {visibleLines.anger && (
                    <Line
                      type="monotone"
                      dataKey="anger"
                      name="愤怒"
                      stroke={EMOTION_CONFIG.anger.color}
                      strokeWidth={1.5}
                      strokeDasharray="4 2"
                      dot={false}
                    />
                  )}
                  {visibleLines.sadness && (
                    <Line
                      type="monotone"
                      dataKey="sadness"
                      name="悲伤"
                      stroke={EMOTION_CONFIG.sadness.color}
                      strokeWidth={1.5}
                      strokeDasharray="4 2"
                      dot={false}
                    />
                  )}
                  {visibleLines.disgust && (
                    <Line
                      type="monotone"
                      dataKey="disgust"
                      name="厌恶"
                      stroke={EMOTION_CONFIG.disgust.color}
                      strokeWidth={1.5}
                      strokeDasharray="4 2"
                      dot={false}
                    />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-56 flex-col items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 text-slate-400">
              <Meh className="h-8 w-8 mb-2" />
              <p className="text-sm font-medium">该视频未检测到持续清晰的人脸表情序列</p>
              <p className="text-xs text-slate-400 mt-1">
                可能原因：摄像头主要对准操作台桌面，操作者面部未完整入镜
              </p>
            </div>
          )}
        </div>
      ) : (
        /* 分步骤表情诊断视图 */
        <div className="space-y-3">
          {(emotionAnalysis?.stepSummary && emotionAnalysis.stepSummary.length > 0) ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {emotionAnalysis.stepSummary.map((step) => {
                const conf = EMOTION_CONFIG[step.dominant as keyof typeof EMOTION_CONFIG] || EMOTION_CONFIG.uncertain;
                return (
                  <div
                    key={step.stepIndex}
                    className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5 space-y-2 hover:bg-slate-50 transition-colors"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="flex h-5 w-5 items-center justify-center rounded-full bg-primary/10 text-primary text-xs font-semibold">
                          {step.stepIndex}
                        </span>
                        <h5 className="text-sm font-medium text-slate-900 truncate">
                          {step.name}
                        </h5>
                      </div>
                      <span className="text-xs text-slate-400 shrink-0">
                        {step.startTime.toFixed(1)}s ~ {step.endTime.toFixed(1)}s
                      </span>
                    </div>

                    <div className="flex items-center justify-between text-xs pt-1">
                      <span className="text-slate-500">主导表情:</span>
                      <span className={`inline-flex items-center gap-1 font-medium px-2 py-0.5 rounded ${conf.bg}`}>
                        <span>{conf.emoji}</span>
                        <span>{conf.label}</span>
                      </span>
                    </div>

                    {/* 专注度/平稳度微进度条 */}
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-slate-400">
                        <span>平静专注度 {Math.round(step.avgCalm * 100)}%</span>
                        {step.avgTense > 0.2 && (
                          <span className="text-orange-500 font-medium">
                            紧张度 {Math.round(step.avgTense * 100)}%
                          </span>
                        )}
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-slate-200 overflow-hidden flex">
                        <div
                          className="h-full bg-blue-500"
                          style={{ width: `${Math.round(step.avgCalm * 100)}%` }}
                        />
                        <div
                          className="h-full bg-orange-500"
                          style={{ width: `${Math.round(step.avgTense * 100)}%` }}
                        />
                        <div
                          className="h-full bg-emerald-500"
                          style={{ width: `${Math.round(step.avgHappy * 100)}%` }}
                        />
                      </div>
                    </div>

                    <p className="text-xs text-slate-600 bg-white/80 rounded p-2 border border-slate-100 leading-relaxed">
                      {step.diagnostic}
                    </p>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-200 p-6 text-center text-sm text-slate-500">
              当前实验未定义细分步骤时间段，折线图展示全局连续时序变化。
            </div>
          )}
        </div>
      )}

      {/* 底部各表情分布小标签与注脚 */}
      <div className="border-t border-slate-100 pt-3 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
        {emotionAnalysis?.distribution && Object.keys(emotionAnalysis.distribution).length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(emotionAnalysis.distribution).map(([label, count]) => (
              <span
                key={label}
                className="rounded-md bg-slate-100 px-2.5 py-1 text-xs text-slate-600"
              >
                {label}: {count} 帧 ({Math.round(((count as number) / totalFrames) * 100)}%)
              </span>
            ))}
          </div>
        )}
        <p className="text-[11px] text-slate-400">
          {emotionAnalysis?.note || '结果仅表示可见面部动作候选，证据不足时标记为不确定'}
        </p>
      </div>
    </div>
  );
}

// 自定义悬浮气泡 (Tooltip)
interface TooltipPayloadItem {
  payload: {
    time: number;
    formattedTime: string;
    dominant: string;
    stepIndex?: number | null;
    stepName: string;
    anger: number;
    disgust: number;
    fear: number;
    happiness: number;
    neutral: number;
    sadness: number;
    surprise: number;
  };
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: TooltipPayloadItem[];
}

function CustomTooltip({ active, payload }: CustomTooltipProps) {
  if (!active || !payload || !payload.length) return null;

  const data = payload[0].payload;
  const domConfig = EMOTION_CONFIG[data.dominant as keyof typeof EMOTION_CONFIG] || EMOTION_CONFIG.uncertain;

  return (
    <div className="rounded-xl border border-slate-200 bg-white/95 p-3.5 shadow-xl backdrop-blur-md text-xs space-y-2.5 min-w-56">
      <div className="flex items-center justify-between border-b border-slate-100 pb-2">
        <div className="flex items-center gap-1.5 font-medium text-slate-800">
          <Clock className="h-3.5 w-3.5 text-slate-400" />
          <span>时间: {data.formattedTime} ({Number(data.time).toFixed(1)}s)</span>
        </div>
        <span className="text-base">{domConfig.emoji}</span>
      </div>

      {/* 当前所属实验步骤 */}
      <div className="rounded-md bg-blue-50/80 px-2.5 py-1.5 text-blue-800 border border-blue-100">
        <div className="text-[10px] text-blue-500 font-semibold uppercase tracking-wider">
          对应实验步骤
        </div>
        <div className="font-medium text-xs mt-0.5 truncate">
          {data.stepIndex ? `步骤 ${data.stepIndex}: ` : ''}
          {data.stepName}
        </div>
      </div>

      {/* 各情绪置信度数值 */}
      <div className="space-y-1 pt-0.5">
        <div className="flex items-center justify-between text-slate-600">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-blue-600" />
            中性:
          </span>
          <span className="font-semibold">{data.neutral}%</span>
        </div>

        <div className="flex items-center justify-between text-slate-600">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-emerald-600" />
            开心:
          </span>
          <span className="font-semibold">{data.happiness}%</span>
        </div>

        <div className="flex items-center justify-between text-slate-600">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-purple-600" />
            惊讶:
          </span>
          <span className="font-semibold">{data.surprise}%</span>
        </div>

        {(data.fear > 15 || data.anger > 15 || data.sadness > 15 || data.disgust > 15) && (
          <div className="flex items-center justify-between text-slate-500 border-t border-slate-100 pt-1">
            <span>其他表情波动:</span>
            <span>
              {data.fear > 15 ? `恐惧 ${data.fear}% ` : ''}
              {data.anger > 15 ? `愤怒 ${data.anger}% ` : ''}
              {data.sadness > 15 ? `悲伤 ${data.sadness}% ` : ''}
              {data.disgust > 15 ? `厌恶 ${data.disgust}%` : ''}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
