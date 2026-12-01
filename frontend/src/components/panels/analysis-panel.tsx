'use client';

import { useState, useRef, useCallback, useEffect } from 'react';
import { SubjectId, SUBJECT_CONFIGS } from '@/lib/experiment-config';
import { CustomExperiment, useCustomExperiments } from './custom-experiment-form';
import { EmotionTimelineChart, StepItem, type EmotionAnalysisData } from './emotion-timeline-chart';
import { ExperimentEvaluationView } from './experiment-evaluation-view';
import { VideoDropZone } from './video-drop-zone';
import { ignoreStrayFileDrag, videoFileError } from '@/lib/video-upload';
import { uploadedVideoPlaybackUrl, type ExperimentEvaluation } from '@/lib/experiment-evaluation';
import {
  DEFAULT_SYSTEM_SETTINGS,
  normalizeSystemSettings,
  SystemSettings,
  toAnalysisRuntimeSettings,
} from '@/lib/system-settings';
import {
  Upload,
  Camera,
  Square,
  Loader2,
  CheckCircle2,
  AlertCircle,
  X,
  RotateCcw,
  ScanEye,
  FileText,
  TrendingUp,
  Lightbulb,
  ClipboardList,
  ShieldAlert,
} from 'lucide-react';

interface FrameData {
  url: string;
  timestamp: number;
}

interface ActionItem {
  time: string;
  action: string;
  status: 'correct' | 'warning' | 'error';
  detail: string;
}

interface AnalysisReport {
  overallScore: number | null;
  requiresReview?: boolean;
  completenessScore: number;
  complianceScore: number;
  operationScore: number;
  safetyScore: number;
  recognizedActions: ActionItem[];
  completedSteps: string[];
  missingSteps: string[];
  issues: string[];
  suggestions: string[];
  summary: string;
  scoreDetails?: { name: string; score: number; detail: string }[];
}

type Phase = 'select-type' | 'select-mode' | 'analyzing' | 'result';
interface RecentEvaluation { taskId: string; videoUrl: string; typeId: string; name: string }

export function AnalysisPanel({ subject, initialTypeId, initialCustom }: {
  subject: SubjectId;
  initialTypeId?: string | null;
  initialCustom?: { id: string; name: string; description: string; steps: { name: string; actionType: string }[] } | null;
}) {
  const config = SUBJECT_CONFIGS[subject];
  const [phase, setPhase] = useState<Phase>('select-type');
  const [selectedTypeId, setSelectedTypeId] = useState<string | null>(null);
  const [selectedCustom, setSelectedCustom] = useState<CustomExperiment | null>(null);
  const [mode, setMode] = useState<'upload' | 'camera' | null>(null);
  const { experiments: customExperiments } = useCustomExperiments(subject);

  // 从首页点击进入：自动选中实验并跳到上传界面
  useEffect(() => {
    if (initialCustom) {
      setSelectedCustom(initialCustom as CustomExperiment);
      setSelectedTypeId('custom');
      setPhase('select-mode');
    } else if (initialTypeId && config.types.some((t) => t.id === initialTypeId)) {
      setSelectedTypeId(initialTypeId);
      setSelectedCustom(null);
      setPhase('select-mode');
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialTypeId, initialCustom]);

  // Video state
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>('');
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Camera state
  const videoRef = useRef<HTMLVideoElement>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const [cameraActive, setCameraActive] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);

  // Analysis state
  const [frames, setFrames] = useState<FrameData[]>([]);
  const [analysisText, setAnalysisText] = useState('');
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [evaluation, setEvaluation] = useState<ExperimentEvaluation | null>(null);
  const [evaluationTaskId, setEvaluationTaskId] = useState<string | null>(null);
  const [reviewRevision, setReviewRevision] = useState(0);
  const [recentEvaluation, setRecentEvaluation] = useState<RecentEvaluation | null>(null);
  const restoreController = useRef<AbortController | null>(null);
  const [emotionAnalysis, setEmotionAnalysis] = useState<Record<string, unknown> | null>(null);
  const [safetyAnalysis, setSafetyAnalysis] = useState<Record<string, unknown> | null>(null);
  const [analysisSteps, setAnalysisSteps] = useState<StepItem[]>([]);
  const [progress, setProgress] = useState(0);
  const [statusMsg, setStatusMsg] = useState('');
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [systemSettings, setSystemSettings] = useState<SystemSettings>(() => ({
    ...DEFAULT_SYSTEM_SETTINGS,
  }));

  useEffect(() => {
    try {
      const stored = localStorage.getItem(`settings_${subject}`);
      setSystemSettings(
        stored
          ? normalizeSystemSettings(JSON.parse(stored) as unknown)
          : { ...DEFAULT_SYSTEM_SETTINGS }
      );
    } catch {
      setSystemSettings({ ...DEFAULT_SYSTEM_SETTINGS });
    }
  }, [subject]);

  const selectedType = config.types.find((t) => t.id === selectedTypeId);

  useEffect(() => {
    try {
      const stored = localStorage.getItem(`last-experiment-evaluation:${subject}`);
      if (stored) {
        const recent = JSON.parse(stored) as Partial<RecentEvaluation>;
        if (typeof recent.taskId === 'string' && /^[a-f0-9]{32}$/.test(recent.taskId)
            && typeof recent.videoUrl === 'string' && typeof recent.typeId === 'string' && typeof recent.name === 'string') {
          setRecentEvaluation(recent as RecentEvaluation);
        }
      }
    } catch { /* Local recovery is optional when browser storage is unavailable. */ }
    return () => restoreController.current?.abort();
  }, [subject]);

  useEffect(() => {
    window.addEventListener('dragover', ignoreStrayFileDrag);
    window.addEventListener('drop', ignoreStrayFileDrag);
    return () => {
      window.removeEventListener('dragover', ignoreStrayFileDrag);
      window.removeEventListener('drop', ignoreStrayFileDrag);
    };
  }, []);

  async function restoreRecentEvaluation() {
    if (!recentEvaluation) return;
    restoreController.current?.abort();
    const controller = new AbortController();
    restoreController.current = controller;
    setAnalysisError(null); setPhase('analyzing'); setProgress(0);
    setStatusMsg('正在读取上次实验评价…');
    setSelectedTypeId(recentEvaluation.typeId); setVideoUrl(recentEvaluation.videoUrl);
    setEvaluation(null); setReport(null);
    try {
      for (let attempt = 0; attempt < 850; attempt++) {
        const response = await fetch(`/api/analysis-tasks/${recentEvaluation.taskId}`, { cache: 'no-store', signal: controller.signal });
        const data = await response.json() as { error?: string; message?: string; status?: string; progress?: number;
          result?: { experimentEvaluation?: ExperimentEvaluation; reviewRevision?: number; emotionAnalysis?: Record<string, unknown>; safetyAnalysis?: Record<string, unknown> } };
        if (!response.ok) throw new Error(data.error || '读取实验评价失败');
        if (data.status === 'completed') {
          if (!data.result?.experimentEvaluation) throw new Error('任务没有实验步骤评价');
          setEvaluation(data.result.experimentEvaluation); setEvaluationTaskId(recentEvaluation.taskId);
          setReviewRevision(data.result.reviewRevision ?? 0);
          setEmotionAnalysis(data.result.emotionAnalysis ?? null); setSafetyAnalysis(data.result.safetyAnalysis ?? null);
          setPhase('result'); return;
        }
        if (data.status === 'error' || data.status === 'interrupted') throw new Error(data.message || '任务已中断，请重新提交');
        setProgress(data.progress ?? 0); setStatusMsg(data.message || '等待实验分析完成…');
        await new Promise((resolve) => setTimeout(resolve, 2000));
        if (controller.signal.aborted) return;
      }
      throw new Error('任务仍在处理，请稍后恢复评价');
    } catch (cause) {
      if (!controller.signal.aborted) {
        setAnalysisError(cause instanceof Error ? cause.message : '读取失败'); setPhase('result');
      }
    }
  }

  // File upload handler
  const handleFileUpload = useCallback(async (file: File) => {
    const invalidFile = videoFileError(file.name);
    if (invalidFile) {
      setUploadError(invalidFile);
      return;
    }
    const maxSize = systemSettings.maxVideoSize * 1024 * 1024;
    if (file.size > maxSize) {
      setUploadError(`视频大小不能超过 ${systemSettings.maxVideoSize} MB`);
      return;
    }

    setUploading(true);
    setUploadError(null);
    try {
      const formData = new FormData();
      formData.append('video', file);
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      if (!response.ok || !data.success) {
        throw new Error(data.error || '上传失败');
      }
      setVideoUrl(data.videoUrl);
      setFileName(file.name);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : '上传失败');
    } finally {
      setUploading(false);
    }
  }, [systemSettings.maxVideoSize]);

  // Camera handlers
  const startCamera = useCallback(async () => {
    setCameraError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: systemSettings.inputImageSize },
          height: {
            ideal: Math.round((systemSettings.inputImageSize * 9) / 16),
          },
        },
        audio: systemSettings.enableAudio,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `无法访问摄像头: ${err.message}`
          : '无法访问摄像头，请检查权限设置'
      );
    }
  }, [systemSettings.enableAudio, systemSettings.inputImageSize]);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setRecording(false);
  }, []);

  const startRecording = useCallback(() => {
    if (!streamRef.current) return;
    chunksRef.current = [];
    const recorder = new MediaRecorder(streamRef.current, {
      mimeType: 'video/webm;codecs=vp9',
    });
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunksRef.current.push(e.data);
    };
    recorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: 'video/webm' });
      setRecordedBlob(blob);
      setRecordedUrl(URL.createObjectURL(blob));
    };
    recorder.start();
    mediaRecorderRef.current = recorder;
    setRecording(true);
  }, []);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      mediaRecorderRef.current.stop();
    }
    setRecording(false);
  }, []);

  // Upload recorded video
  const uploadRecordedVideo = useCallback(async () => {
    if (!recordedBlob) return;
    const maxSize = systemSettings.maxVideoSize * 1024 * 1024;
    if (recordedBlob.size > maxSize) {
      setUploadError(`录制视频大小不能超过 ${systemSettings.maxVideoSize} MB`);
      return;
    }
    setUploading(true);
    setUploadError(null);
    try {
      const file = new File([recordedBlob], `camera_recording_${Date.now()}.webm`, {
        type: 'video/webm',
      });
      const formData = new FormData();
      formData.append('video', file);
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      if (!response.ok || !data.success) {
        throw new Error(data.error || '上传失败');
      }
      setVideoUrl(data.videoUrl);
      setFileName(file.name);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : '上传失败');
    } finally {
      setUploading(false);
    }
  }, [recordedBlob, systemSettings.maxVideoSize]);

  // Start AI analysis via SSE
  const startAnalysis = useCallback(async () => {
    if (!videoUrl || !selectedTypeId) return;

    setPhase('analyzing');
    setFrames([]);
    setAnalysisText('');
    setReport(null);
    setEvaluation(null);
    setEvaluationTaskId(null);
    setReviewRevision(0);
    setEmotionAnalysis(null);
    setSafetyAnalysis(null);
    setAnalysisSteps([]);
    setProgress(0);
    setStatusMsg('正在初始化分析...');
    setAnalysisError(null);

    try {
      const response = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          videoUrl,
          typeId: selectedTypeId,
          subject,
          settings: toAnalysisRuntimeSettings(systemSettings),
          // 优先用所选实验的关键步骤（预置实验的 keySteps 或自定义实验的步骤）
          keySteps: selectedCustom ? undefined : selectedType?.keySteps,
          customSteps: selectedCustom?.steps || undefined,
          customExperimentName: selectedCustom?.name || undefined,
          // 自定义实验评分规则（仅自定义实验生效，预置实验固定按内置评分规程评分）
          analysisConfig: selectedCustom
            ? {
                durationMin: systemSettings.durationMin || undefined,
                durationMax: systemSettings.durationMax || undefined,
                handStrictness: systemSettings.handStrictness,
              }
            : undefined,
        }),
      });

      if (!response.ok) {
        throw new Error('分析请求失败');
      }

      const reader = response.body?.getReader();
      if (!reader) throw new Error('无法读取响应流');

      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (const eventStr of events) {
          const lines = eventStr.split('\n');
          let eventType = '';
          let dataStr = '';
          for (const line of lines) {
            if (line.startsWith('event: ')) eventType = line.slice(7);
            if (line.startsWith('data: ')) dataStr = line.slice(6);
          }
          if (!eventType || !dataStr) continue;

          try {
            const data = JSON.parse(dataStr);
            switch (eventType) {
              case 'status':
                setStatusMsg(data.message || '');
                setProgress(data.progress || 0);
                if (typeof data.taskId === 'string') {
                  const recent = { taskId: data.taskId, videoUrl, typeId: selectedTypeId, name: selectedCustom?.name || selectedType?.name || '实验评价' };
                  setRecentEvaluation(recent);
                  try { localStorage.setItem(`last-experiment-evaluation:${subject}`, JSON.stringify(recent)); }
                  catch { /* The task ID remains visible in the evaluation report. */ }
                }
                break;
              case 'frames':
                setFrames(data.frames || []);
                break;
              case 'analysis':
                setAnalysisText((prev) => prev + (data.content || ''));
                break;
              case 'result':
                setReport(data.evaluation ? null : data.report || null);
                setEvaluation(data.evaluation || null);
                setEvaluationTaskId(data.taskId || null);
                setReviewRevision(data.reviewRevision ?? 0);
                setEmotionAnalysis(data.emotionAnalysis || null);
                setSafetyAnalysis(data.safetyAnalysis || null);
                setAnalysisSteps(data.steps || []);
                break;
              case 'error':
                setAnalysisError(data.message || '分析过程中发生错误');
                break;
              case 'done':
                break;
            }
          } catch {
            // Skip malformed events
          }
        }
      }

      setPhase('result');
    } catch (err) {
      setAnalysisError(
        err instanceof Error ? err.message : '分析过程中发生错误'
      );
      setPhase('result');
    }
  }, [videoUrl, selectedTypeId, selectedType, selectedCustom, subject, systemSettings]);

  // Reset to start
  const reset = useCallback(() => {
    setPhase('select-type');
    setSelectedTypeId(null);
    setMode(null);
    setVideoUrl(null);
    setFileName('');
    setFrames([]);
    setAnalysisText('');
    setEvaluation(null);
    setEvaluationTaskId(null);
    setReport(null);
    setEmotionAnalysis(null);
    setSafetyAnalysis(null);
    setAnalysisSteps([]);
    setProgress(0);
    setStatusMsg('');
    setAnalysisError(null);
    setRecordedBlob(null);
    setRecordedUrl(null);
    stopCamera();
  }, [stopCamera]);


  return (
    <div className="space-y-6">
      {/* Step indicator */}
      <div className="flex items-center gap-2 text-sm">
        <StepDot num={1} label="选择实验类型" active={phase === 'select-type'} done={phase !== 'select-type'} />
        <StepLine />
        <StepDot num={2} label="上传/录制视频" active={phase === 'select-mode'} done={phase === 'analyzing' || phase === 'result'} />
        <StepLine />
        <StepDot num={3} label="AI评估" active={phase === 'analyzing'} done={phase === 'result'} />
        <StepLine />
        <StepDot num={4} label="评估结果" active={phase === 'result'} done={false} />
      </div>

      {/* Phase 1: Type Selection */}
      {phase === 'select-type' && (
        <div className="space-y-4 animate-fade-in-up">
          {recentEvaluation && <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border bg-white p-4">
            <span className="text-sm text-slate-700">上次评价：{recentEvaluation.name}</span>
            <button className="text-sm font-medium text-primary underline" onClick={() => void restoreRecentEvaluation()}>恢复上次实验评价</button>
          </div>}
          <h3 className="text-sm font-semibold text-slate-900">选择评估的实验类型</h3>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {config.types.map((type) => (
              <button
                key={type.id}
                onClick={() => {
                  setSelectedTypeId(type.id);
                  setSelectedCustom(null);
                  setPhase('select-mode');
                }}
                className={`group rounded-xl border p-4 text-left transition-all hover:shadow-md ${
                  selectedTypeId === type.id
                    ? `${config.colorBorder} ${config.colorBg}`
                    : 'border-slate-200 bg-white hover:border-slate-300'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h4 className={`font-medium ${selectedTypeId === type.id ? config.colorText : 'text-slate-900'}`}>
                      {type.name}
                    </h4>
                    <p className="mt-1 text-xs text-slate-500">{type.description}</p>
                    <div className="mt-3 flex flex-wrap gap-1">
                      {type.keySteps.map((step, i) => (
                        <span key={i} className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-500">
                          {i + 1}. {step}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </button>
            ))}

            {/* 用户自定义实验 */}
            {customExperiments.map((exp) => (
              <button
                key={exp.id}
                onClick={() => {
                  setSelectedTypeId('custom');
                  setSelectedCustom(exp);
                  setPhase('select-mode');
                }}
                className="group rounded-xl border p-4 text-left transition-all hover:shadow-md border-purple-200 bg-purple-50/50 hover:border-purple-400"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <h4 className="font-medium text-purple-800">🔧 {exp.name}</h4>
                    <p className="mt-1 text-xs text-slate-500">
                      {exp.description || '自定义实验类型'}（{exp.steps.length}个步骤）
                    </p>
                    <div className="mt-3 flex flex-wrap gap-1">
                      {exp.steps.map((step, i) => (
                        <span key={i} className="rounded bg-purple-100 px-1.5 py-0.5 text-xs text-purple-600">
                          {i + 1}. {step.name}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </button>
            ))}

            {/* 提示：自定义实验在实验管理中创建 */}
            <div className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 p-4 text-slate-400">
              <span className="text-2xl">🔧</span>
              <span className="mt-2 text-sm font-medium">需要新的实验类型？</span>
              <span className="mt-1 text-xs">请到“实验管理”页创建自定义实验</span>
            </div>
          </div>
        </div>
      )}

      {/* Phase 2: Mode Selection */}
      {phase === 'select-mode' && (
        <div className="space-y-4 animate-fade-in-up">
          {/* Selected type header */}
          <div className={`rounded-lg border ${config.colorBorder} ${config.colorBg} px-4 py-3 flex items-center justify-between`}>
            <div>
              <span className="text-xs text-slate-500">当前实验类型</span>
              <p className={`font-medium ${config.colorText}`}>
                {selectedCustom ? `🔧 ${selectedCustom.name}` : selectedType?.name}
              </p>
            </div>
            <button
              onClick={() => setPhase('select-type')}
              className="text-xs text-slate-500 hover:text-slate-700 underline"
            >
              重新选择
            </button>
          </div>

          {/* Mode tabs */}
          <div className="flex gap-2">
            <ModeButton
              active={mode === 'upload'}
              onClick={() => { setMode('upload'); stopCamera(); }}
              icon={Upload}
              label="预录实验分析"
              desc="上传本地视频"
            />
            <ModeButton
              active={mode === 'camera'}
              onClick={() => { setMode('camera'); }}
              icon={Camera}
              label="实时实验分析"
              desc="调用摄像头录制"
            />
          </div>

          {/* Upload area */}
          {mode === 'upload' && (
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              {uploadError && (
                <div className="mb-3 flex items-center gap-2 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-600">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  {uploadError}
                </div>
              )}

              {!videoUrl ? (
                <VideoDropZone
                  uploading={uploading}
                  maxSizeMb={systemSettings.maxVideoSize}
                  onFile={handleFileUpload}
                  onError={setUploadError}
                />
              ) : (
                <div className="space-y-3">
                  <div className="flex items-center gap-2 text-sm text-green-600">
                    <CheckCircle2 className="h-4 w-4" />
                    视频已上传: {fileName}
                  </div>
                  <video
                    src={uploadedVideoPlaybackUrl(videoUrl)}
                    controls
                    className="w-full rounded-lg border border-slate-200"
                    style={{ maxHeight: '360px' }}
                  />
                  <button
                    onClick={() => { setVideoUrl(null); setFileName(''); }}
                    className="text-xs text-slate-500 hover:text-red-500"
                  >
                    重新上传
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Camera area */}
          {mode === 'camera' && (
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              {cameraError && (
                <div className="mb-3 flex items-center gap-2 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-600">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  {cameraError}
                </div>
              )}

              <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-900" style={{ aspectRatio: '16/9' }}>
                <video
                  ref={videoRef}
                  className="w-full h-full object-cover"
                  muted
                  playsInline
                />
                {recording && (
                  <div className="absolute top-3 left-3 flex items-center gap-1.5 rounded-full bg-red-500 px-2.5 py-1 text-xs font-medium text-white">
                    <span className="h-2 w-2 rounded-full bg-white animate-pulse" />
                    录制中
                  </div>
                )}
                {!cameraActive && !recordedUrl && (
                  <div className="absolute inset-0 flex items-center justify-center">
                    <button
                      onClick={startCamera}
                      className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2 text-sm font-medium text-slate-900 hover:bg-slate-100"
                    >
                      <Camera className="h-4 w-4" />
                      开启摄像头
                    </button>
                  </div>
                )}
                {recordedUrl && (
                  <video
                    src={recordedUrl}
                    controls
                    className="w-full h-full object-contain"
                  />
                )}
              </div>

              {/* Camera controls */}
              <div className="mt-3 flex items-center gap-2">
                {cameraActive && !recordedUrl && (
                  <>
                    {!recording ? (
                      <button
                        onClick={startRecording}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-red-500 px-4 py-2 text-sm font-medium text-white hover:bg-red-600"
                      >
                        <Square className="h-4 w-4" />
                        开始录制
                      </button>
                    ) : (
                      <button
                        onClick={stopRecording}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-slate-700 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800"
                      >
                        <Square className="h-4 w-4" />
                        停止录制
                      </button>
                    )}
                    <button
                      onClick={stopCamera}
                      className="rounded-lg border border-slate-200 px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-50"
                    >
                      关闭摄像头
                    </button>
                  </>
                )}
                {recordedUrl && !videoUrl && (
                  <>
                    <button
                      onClick={uploadRecordedVideo}
                      disabled={uploading}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:opacity-90 disabled:opacity-50"
                    >
                      {uploading ? (
                        <>
                          <Loader2 className="h-4 w-4 animate-spin" />
                          上传中...
                        </>
                      ) : (
                        <>
                          <Upload className="h-4 w-4" />
                          上传录制视频
                        </>
                      )}
                    </button>
                    <button
                      onClick={() => { setRecordedUrl(null); setRecordedBlob(null); startCamera(); }}
                      className="rounded-lg border border-slate-200 px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-50"
                    >
                      重新录制
                    </button>
                  </>
                )}
              </div>
            </div>
          )}

          {/* Start evaluation button */}
          {videoUrl && (
            <button
              onClick={startAnalysis}
              className="inline-flex items-center gap-2 rounded-lg bg-primary px-6 py-3 text-sm font-semibold text-primary-foreground transition-all hover:opacity-90 hover:shadow-lg animate-fade-in-up"
            >
              <ScanEye className="h-5 w-5" />
              开始评估
            </button>
          )}
        </div>
      )}

      {/* Phase 3: Analyzing */}
      {phase === 'analyzing' && (
        <div className="space-y-4">
          {/* Progress bar */}
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <div className="flex items-center gap-3 mb-3">
              <Loader2 className="h-5 w-5 animate-spin text-primary" />
              <span className="text-sm font-medium text-slate-900">{statusMsg}</span>
              <span className="ml-auto text-sm font-mono tabular-nums text-slate-400">{progress}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className="h-full rounded-full bg-primary transition-all duration-500"
                style={{ width: `${progress}%` }}
              />
            </div>
            <div className="mt-3 flex items-center gap-1.5 text-xs text-slate-400">
              {progress < 30 && <span>提取视频关键帧</span>}
              {progress >= 30 && progress < 85 && <span>AI逐帧分析中</span>}
              {progress >= 85 && <span>生成评估报告</span>}
            </div>
          </div>

          {/* Frame thumbnails */}
          {systemSettings.showFrameThumbnails && frames.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <h4 className="text-sm font-semibold text-slate-900 mb-3">提取的关键帧</h4>
              <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
                {frames.map((frame, i) => (
                  <div key={i} className="relative aspect-video overflow-hidden rounded-lg border border-slate-200">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={frame.url}
                      alt={`Frame ${i + 1}`}
                      className="w-full h-full object-cover"
                    />
                    <span className="absolute bottom-1 right-1 rounded bg-black/60 px-1 py-0.5 text-xs text-white">
                      {frame.timestamp.toFixed(1)}s
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Streaming analysis */}
          {analysisText && (
            <div className="rounded-xl border border-slate-200 bg-white p-5">
              <h4 className="text-sm font-semibold text-slate-900 mb-3 flex items-center gap-2">
                <FileText className="h-4 w-4 text-primary" />
                逐帧分析
              </h4>
              <div className="max-h-96 overflow-y-auto scrollbar-thin whitespace-pre-wrap text-sm leading-relaxed text-slate-700">
                {analysisText}
                <span className="inline-block w-2 h-4 bg-primary animate-pulse ml-0.5" />
              </div>
            </div>
          )}
        </div>
      )}

      {/* Phase 4: Results */}
      {phase === 'result' && (
        <div className="space-y-4 animate-fade-in-up">
          {analysisError ? (
            <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-center">
              <AlertCircle className="mx-auto h-8 w-8 text-red-400" />
              <p className="mt-2 text-sm font-medium text-red-600">{analysisError}</p>
              <button
                onClick={reset}
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-white px-4 py-2 text-sm font-medium text-red-600 hover:bg-red-50"
              >
                <RotateCcw className="h-4 w-4" />
                重新评估
              </button>
            </div>
          ) : evaluation && evaluationTaskId ? (
            <>
              <ExperimentEvaluationView key={evaluationTaskId} evaluation={evaluation} revision={reviewRevision}
                taskId={evaluationTaskId} videoUrl={videoUrl} onReset={reset} onReanalyze={() => void startAnalysis()} safetyAnalysis={safetyAnalysis}
                onSaved={(updated, revision) => { setEvaluation(updated); setReviewRevision(revision); }} />
              {emotionAnalysis && <EmotionTimelineChart emotionAnalysis={emotionAnalysis as EmotionAnalysisData} steps={analysisSteps} />}
            </>
          ) : report ? (
            <>
              <AnalysisReportView
                report={report}
                subject={subject}
                onReset={reset}
                emotionAnalysis={emotionAnalysis}
                safetyAnalysis={safetyAnalysis}
                steps={analysisSteps}
              />
            </>
          ) : (
            <div className="rounded-xl border border-slate-200 bg-white p-6 text-center">
              <Loader2 className="mx-auto h-8 w-8 animate-spin text-slate-400" />
              <p className="mt-2 text-sm text-slate-500">正在处理结果...</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// --- Sub Components ---

function StepDot({ num, label, active, done }: { num: number; label: string; active: boolean; done: boolean }) {
  return (
    <div className="flex items-center gap-1.5">
      <div className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-medium transition-colors ${
        done ? 'bg-primary text-primary-foreground'
        : active ? 'bg-primary text-primary-foreground ring-4 ring-primary/20'
        : 'bg-slate-200 text-slate-400'
      }`}>
        {done ? <CheckCircle2 className="h-3.5 w-3.5" /> : num}
      </div>
      <span className={`text-xs hidden sm:inline ${active || done ? 'font-medium text-slate-900' : 'text-slate-400'}`}>
        {label}
      </span>
    </div>
  );
}

function StepLine() {
  return <div className="h-px flex-1 bg-slate-200" />;
}

function ModeButton({ active, onClick, icon: Icon, label, desc }: {
  active: boolean;
  onClick: () => void;
  icon: typeof Upload;
  label: string;
  desc: string;
}) {
  return (
    <button
      onClick={onClick}
      className={`flex-1 rounded-xl border p-4 text-left transition-all ${
        active ? 'border-primary bg-primary/5 ring-1 ring-primary' : 'border-slate-200 bg-white hover:border-slate-300'
      }`}
    >
      <Icon className={`h-5 w-5 mb-2 ${active ? 'text-primary' : 'text-slate-400'}`} />
      <p className={`text-sm font-medium ${active ? 'text-primary' : 'text-slate-900'}`}>{label}</p>
      <p className="text-xs text-slate-500 mt-0.5">{desc}</p>
    </button>
  );
}

function ScoreCard({ label, score, icon: Icon }: { label: string; score: number; icon: typeof TrendingUp }) {
  const colorClass = score >= 90 ? 'text-green-600' : score >= 80 ? 'text-blue-600' : score >= 60 ? 'text-orange-500' : 'text-red-500';
  const bgClass = score >= 90 ? 'bg-green-50' : score >= 80 ? 'bg-blue-50' : score >= 60 ? 'bg-orange-50' : 'bg-red-50';

  return (
    <div className={`rounded-lg border border-slate-200 p-4 ${bgClass}`}>
      <div className="flex items-center justify-between">
        <Icon className="h-4 w-4 text-slate-400" />
        <span className={`text-2xl font-bold font-mono tabular-nums ${colorClass}`}>{score}</span>
      </div>
      <p className="mt-1.5 text-xs text-slate-500">{label}</p>
    </div>
  );
}

function AnalysisReportView({ report, subject, onReset, emotionAnalysis, safetyAnalysis, steps }: {
  report: AnalysisReport;
  subject: SubjectId;
  onReset: () => void;
  emotionAnalysis?: Record<string, unknown> | null;
  safetyAnalysis?: Record<string, unknown> | null;
  steps?: StepItem[];
}) {
  const config = SUBJECT_CONFIGS[subject as SubjectId];
  const statusConfig = {
    correct: { color: 'text-green-600 bg-green-50 border-green-200', icon: CheckCircle2, label: '正确' },
    warning: { color: 'text-orange-600 bg-orange-50 border-orange-200', icon: AlertCircle, label: '有瑕疵' },
    error: { color: 'text-red-600 bg-red-50 border-red-200', icon: X, label: '错误' },
  };

  return (
    <div className="space-y-4">
      {/* Overall result banner */}
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-lg font-bold text-slate-900">总体评估结果</h3>
            <p className="mt-1 text-sm text-slate-500">{config.name} - 智能评价报告</p>
          </div>
          <div className="text-right">
            {report.overallScore === null ? (
              <>
                <div className="text-2xl font-bold text-amber-600">待复核</div>
                <p className="text-xs text-slate-400">未生成自动总分</p>
              </>
            ) : (
              <>
                <div className={`text-4xl font-bold font-mono tabular-nums ${
                  report.overallScore >= 90 ? 'text-green-600'
                  : report.overallScore >= 80 ? 'text-blue-600'
                  : report.overallScore >= 60 ? 'text-orange-500'
                  : 'text-red-500'
                }`}>
                  {report.overallScore}
                </div>
                <p className="text-xs text-slate-400">
                  {report.requiresReview ? '综合评分 / 100 · 待复核' : '综合评分 / 100'}
                </p>
              </>
            )}
          </div>
        </div>
        {report.summary && (
          <div className="mt-4 rounded-lg bg-slate-50 p-3 text-sm leading-relaxed text-slate-700">
            {report.summary}
          </div>
        )}
      </div>

      {/* Score breakdown */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <ScoreCard label="完整性" score={report.completenessScore || 0} icon={ClipboardList} />
        <ScoreCard label="规范性" score={report.complianceScore || 0} icon={CheckCircle2} />
        <ScoreCard label="操作熟练度" score={report.operationScore || 0} icon={TrendingUp} />
        <ScoreCard label="安全性" score={report.safetyScore || 0} icon={ShieldAlert} />
      </div>

      {/* Action recognition timeline */}
      {report.recognizedActions && report.recognizedActions.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <h4 className="text-sm font-semibold text-slate-900 mb-3 flex items-center gap-2">
            <ScanEye className="h-4 w-4 text-primary" />
            动作识别结果
          </h4>
          <div className="space-y-2">
            {report.recognizedActions.map((action, i) => {
              const sc = statusConfig[action.status] || statusConfig.warning;
              const SIcon = sc.icon;
              return (
                <div key={i} className={`flex items-start gap-3 rounded-lg border p-3 ${sc.color}`}>
                  <SIcon className="h-4 w-4 shrink-0 mt-0.5" />
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="font-mono text-xs text-slate-500">{action.time}</span>
                      <span className="text-sm font-medium text-slate-900">{action.action}</span>
                      <span className={`text-xs font-medium ${sc.color.split(' ')[0]}`}>{sc.label}</span>
                    </div>
                    {action.detail && (
                      <p className="mt-0.5 text-xs text-slate-600">{action.detail}</p>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* 分数构成明细 */}
      {report.scoreDetails && report.scoreDetails.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <h4 className="text-sm font-semibold text-slate-900 mb-3 flex items-center gap-2">
            <TrendingUp className="h-4 w-4 text-primary" />
            分数构成明细
          </h4>
          <div className="space-y-2">
            {report.scoreDetails.map((sd, i) => (
              <div key={i} className="rounded-lg bg-slate-50 px-4 py-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium text-slate-700">
                    {i + 1}. {sd.name}
                  </span>
                  <span className="text-sm font-bold text-slate-900">{sd.score} 分</span>
                </div>
                {sd.detail && (
                  <p className="mt-1 text-xs leading-5 text-slate-500">{sd.detail}</p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Steps completion */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {report.completedSteps && report.completedSteps.length > 0 && (
          <div className="rounded-xl border border-green-200 bg-green-50/50 p-5">
            <h4 className="text-sm font-semibold text-green-700 mb-3 flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4" />
              已完成步骤
            </h4>
            <ul className="space-y-1.5">
              {report.completedSteps.map((step, i) => (
                <li key={i} className="flex items-start gap-2 text-sm text-slate-700">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 mt-0.5 text-green-500" />
                  {step}
                </li>
              ))}
            </ul>
          </div>
        )}
        {report.missingSteps && report.missingSteps.length > 0 && (
          <div className="rounded-xl border border-orange-200 bg-orange-50/50 p-5">
            <h4 className="text-sm font-semibold text-orange-700 mb-3 flex items-center gap-2">
              <AlertCircle className="h-4 w-4" />
              未完成步骤
            </h4>
            <ul className="space-y-1.5">
              {report.missingSteps.map((step, i) => (
                <li key={i} className="flex items-start gap-2 text-sm text-slate-700">
                  <X className="h-3.5 w-3.5 shrink-0 mt-0.5 text-orange-400" />
                  {step}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {/* Issues */}
      {report.issues && report.issues.length > 0 && (
        <div className="rounded-xl border border-red-200 bg-red-50/50 p-5">
          <h4 className="text-sm font-semibold text-red-700 mb-3 flex items-center gap-2">
            <ShieldAlert className="h-4 w-4" />
            发现的问题
          </h4>
          <ul className="space-y-1.5">
            {report.issues.map((issue, i) => (
              <li key={i} className="flex items-start gap-2 text-sm text-slate-700">
                <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-red-400" />
                {issue}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Suggestions */}
      {report.suggestions && report.suggestions.length > 0 && (
        <div className="rounded-xl border border-blue-200 bg-blue-50/50 p-5">
          <h4 className="text-sm font-semibold text-blue-700 mb-3 flex items-center gap-2">
            <Lightbulb className="h-4 w-4" />
            个性化改进建议
          </h4>
          <ul className="space-y-2">
            {report.suggestions.map((suggestion, i) => (
              <li key={i} className="flex items-start gap-2 text-sm text-slate-700">
                <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-blue-100 text-xs font-medium text-blue-600">
                  {i + 1}
                </span>
                {suggestion}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* 实验各步骤情绪变化折线图与诊断 */}
      {emotionAnalysis && (
        <EmotionTimelineChart
          emotionAnalysis={emotionAnalysis as EmotionAnalysisData}
          steps={steps || []}
        />
      )}

      {/* 实验室安全识别结果 */}
      {safetyAnalysis && (
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <h4 className="text-sm font-semibold text-slate-900 mb-3 flex items-center gap-2">
            <span className="text-lg">🛡️</span>
            实验室安全识别
          </h4>
          {(() => {
            const sa = safetyAnalysis as {
              gloveDetection?: { detected?: boolean; coverage?: number; detail?: string };
              beverageAlerts?: { time: number; label: string; confidence: number }[];
              postureRisk?: { count: number; timeline: { time: number; confidence: number }[] };
              behaviorAlerts?: { time: number; label: string; confidence: number }[];
              status?: string;
            };
            return (
              <div className="space-y-3">
                <div className={`flex items-center gap-2 rounded-lg px-4 py-3 ${
                  sa.status === 'safe' ? 'bg-green-50 text-green-700' : 'bg-red-50 text-red-700'
                }`}>
                  <span className="text-lg">{sa.status === 'safe' ? '✅' : '⚠️'}</span>
                  <p className="text-sm font-medium">
                    {sa.status === 'safe' ? '未发现明显安全隐患' : '存在安全隐患，请关注以下项目'}
                  </p>
                </div>

                {/* 防护手套 */}
                {sa.gloveDetection && (
                  <div className="flex items-center justify-between rounded-lg bg-slate-50 px-4 py-2.5">
                    <span className="text-sm text-slate-700">🧤 防护手套佩戴</span>
                    <span className={`text-sm font-medium ${sa.gloveDetection.detected ? 'text-green-600' : 'text-orange-500'}`}>
                      {sa.gloveDetection.detected
                        ? `已检测（覆盖率 ${sa.gloveDetection.coverage}%）`
                        : '未检测到'}
                    </span>
                  </div>
                )}

                {/* 水杯饮料瓶 */}
                {(sa.beverageAlerts?.length || 0) > 0 && (
                  <div className="rounded-lg bg-orange-50 px-4 py-2.5">
                    <p className="text-sm font-medium text-orange-700">
                      🥤 检测到水杯/饮料瓶 × {sa.beverageAlerts?.length}
                    </p>
                    <p className="mt-1 text-xs text-orange-500">
                      实验区不应出现个人饮品：{sa.beverageAlerts?.map(a => `${a.time}s`).join('、')}
                    </p>
                  </div>
                )}

                {/* 姿态风险 */}
                {(sa.postureRisk?.count || 0) > 0 && (
                  <div className="rounded-lg bg-yellow-50 px-4 py-2.5">
                    <p className="text-sm font-medium text-yellow-700">
                      🧍 姿态风险 × {sa.postureRisk?.count}
                    </p>
                    {(sa.postureRisk?.timeline?.length ?? 0) > 0 && (
                      <p className="mt-1 text-xs text-yellow-500">
                        时段：{(sa.postureRisk?.timeline ?? []).map(p => `${p.time}s`).join('、')}
                      </p>
                    )}
                  </div>
                )}

                {/* 危险行为 */}
                {(sa.behaviorAlerts?.length || 0) > 0 && (
                  <div className="rounded-lg bg-red-50 px-4 py-2.5">
                    <p className="text-sm font-medium text-red-700">🚨 危险行为告警</p>
                    <ul className="mt-1 space-y-1">
                      {sa.behaviorAlerts?.map((b, i) => (
                        <li key={i} className="text-xs text-red-500">
                          {b.time}s: {b.label}（置信度 {b.confidence}）
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            );
          })()}
        </div>
      )}

      {/* Reset button */}
      <div className="flex justify-center pt-2">
        <button
          onClick={onReset}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-5 py-2.5 text-sm font-medium text-slate-600 transition-colors hover:bg-slate-50"
        >
          <RotateCcw className="h-4 w-4" />
          重新评估
        </button>
      </div>
    </div>
  );
}
