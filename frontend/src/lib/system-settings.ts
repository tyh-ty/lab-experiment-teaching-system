export type ModelSensitivity = 'lenient' | 'standard' | 'strict';
export type HandStrictness = 'lenient' | 'normal' | 'strict';

export const INPUT_IMAGE_SIZES = [224, 320, 416, 512, 640, 768, 1024] as const;

export interface SystemSettings {
  sampleFrameCount: number;
  samplingRate: number;
  segmentDuration: number;
  confidenceThreshold: number;
  inputImageSize: number;
  modelSensitivity: ModelSensitivity;
  maxVideoSize: number;
  enableAudio: boolean;
  autoSaveResults: boolean;
  showFrameThumbnails: boolean;
  // 评分标准配置
  durationMin: number;        // 步骤合理时长下限（秒），0=自动按动作类型
  durationMax: number;        // 步骤合理时长上限（秒），0=自动按动作类型
  handStrictness: HandStrictness;  // 手部检测严格程度
}

export type AnalysisRuntimeSettings = Pick<
  SystemSettings,
  | 'sampleFrameCount'
  | 'samplingRate'
  | 'segmentDuration'
  | 'confidenceThreshold'
  | 'inputImageSize'
  | 'modelSensitivity'
>;

export const DEFAULT_SYSTEM_SETTINGS: SystemSettings = {
  sampleFrameCount: 6,
  samplingRate: 1,
  segmentDuration: 10,
  confidenceThreshold: 0.7,
  inputImageSize: 640,
  modelSensitivity: 'standard',
  maxVideoSize: 500,
  enableAudio: false,
  autoSaveResults: true,
  showFrameThumbnails: true,
  // 评分标准（0 = 按动作类型自动调整）
  durationMin: 0,
  durationMax: 0,
  handStrictness: 'normal',
};

function getNumber(
  value: unknown,
  fallback: number,
  min: number,
  max: number
): number {
  const parsed = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.min(max, Math.max(min, parsed));
}

function getBoolean(value: unknown, fallback: boolean): boolean {
  return typeof value === 'boolean' ? value : fallback;
}

export function normalizeSystemSettings(value: unknown): SystemSettings {
  if (!value || typeof value !== 'object') {
    return { ...DEFAULT_SYSTEM_SETTINGS };
  }

  const raw = value as Record<string, unknown>;
  const legacySamplingRate = raw.samplingRate ?? raw.analysisFps;
  const inputImageSize = Math.round(
    getNumber(
      raw.inputImageSize,
      DEFAULT_SYSTEM_SETTINGS.inputImageSize,
      INPUT_IMAGE_SIZES[0],
      INPUT_IMAGE_SIZES[INPUT_IMAGE_SIZES.length - 1]
    )
  );
  const normalizedImageSize = INPUT_IMAGE_SIZES.includes(
    inputImageSize as (typeof INPUT_IMAGE_SIZES)[number]
  )
    ? inputImageSize
    : DEFAULT_SYSTEM_SETTINGS.inputImageSize;
  const sensitivity =
    raw.modelSensitivity === 'lenient' ||
    raw.modelSensitivity === 'standard' ||
    raw.modelSensitivity === 'strict'
      ? raw.modelSensitivity
      : DEFAULT_SYSTEM_SETTINGS.modelSensitivity;

  return {
    sampleFrameCount: Math.round(
      getNumber(
        raw.sampleFrameCount,
        DEFAULT_SYSTEM_SETTINGS.sampleFrameCount,
        1,
        60
      )
    ),
    samplingRate: getNumber(
      legacySamplingRate,
      DEFAULT_SYSTEM_SETTINGS.samplingRate,
      0.1,
      10
    ),
    segmentDuration: getNumber(
      raw.segmentDuration,
      DEFAULT_SYSTEM_SETTINGS.segmentDuration,
      1,
      120
    ),
    confidenceThreshold: getNumber(
      raw.confidenceThreshold,
      DEFAULT_SYSTEM_SETTINGS.confidenceThreshold,
      0.1,
      0.99
    ),
    inputImageSize: normalizedImageSize,
    modelSensitivity: sensitivity,
    maxVideoSize: Math.round(
      getNumber(
        raw.maxVideoSize,
        DEFAULT_SYSTEM_SETTINGS.maxVideoSize,
        10,
        1024
      )
    ),
    enableAudio: getBoolean(
      raw.enableAudio,
      DEFAULT_SYSTEM_SETTINGS.enableAudio
    ),
    autoSaveResults: getBoolean(
      raw.autoSaveResults,
      DEFAULT_SYSTEM_SETTINGS.autoSaveResults
    ),
    showFrameThumbnails: getBoolean(
      raw.showFrameThumbnails,
      DEFAULT_SYSTEM_SETTINGS.showFrameThumbnails
    ),
    durationMin: getNumber(raw.durationMin, 0, 0, 600),
    durationMax: getNumber(raw.durationMax, 0, 0, 3600),
    handStrictness:
      raw.handStrictness === 'lenient' ||
      raw.handStrictness === 'normal' ||
      raw.handStrictness === 'strict'
        ? raw.handStrictness
        : DEFAULT_SYSTEM_SETTINGS.handStrictness,
  };
}

export function toAnalysisRuntimeSettings(
  settings: SystemSettings
): AnalysisRuntimeSettings {
  return {
    sampleFrameCount: settings.sampleFrameCount,
    samplingRate: settings.samplingRate,
    segmentDuration: settings.segmentDuration,
    confidenceThreshold: settings.confidenceThreshold,
    inputImageSize: settings.inputImageSize,
    modelSensitivity: settings.modelSensitivity,
  };
}
