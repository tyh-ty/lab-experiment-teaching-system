export type ModelSlotId =
  | 'frame-perception'
  | 'action-boundary'
  | 'interaction-feedback'
  | 'teaching-evaluation';

export interface ModelSlotDefinition {
  id: ModelSlotId;
  stage: number;
  name: string;
  shortName: string;
  responsibility: string;
  defaultEndpoint: string;
  inputs: string[];
  outputs: string[];
  workspaceTitle: string;
  workspaceZones: string[];
}

export interface ModelRuntimeConfig {
  modelName: string;
  endpoint: string;
  enabled: boolean;
  promptReference: string;
}

export const MODEL_PIPELINE_SLOTS: ModelSlotDefinition[] = [
  {
    id: 'frame-perception',
    stage: 1,
    name: '模型 1 · 逐帧感知',
    shortName: '逐帧感知',
    responsibility: '逐帧判断视频中的动作、对象、状态与置信度。',
    defaultEndpoint: '/api/models/frame-perception',
    inputs: ['视频帧', '帧时间戳', '实验动作定义'],
    outputs: ['逐帧动作判断', '关键对象与状态', '置信度'],
    workspaceTitle: '逐帧判断界面',
    workspaceZones: ['视频帧预览', '帧级动作判断', '对象与置信度'],
  },
  {
    id: 'action-boundary',
    stage: 2,
    name: '模型 2 · 动作合并与边界',
    shortName: '合并与边界',
    responsibility: '合并相似动作，判别动作开始与结束边界，形成连续步骤。',
    defaultEndpoint: '/api/models/action-boundary',
    inputs: ['模型 1 逐帧输出', '帧时间序列'],
    outputs: ['感知输出', '动作边界', '步骤输出', '过程解释'],
    workspaceTitle: '合并判断界面',
    workspaceZones: ['动作时间轴', '相似动作合并', '边界与步骤解释'],
  },
  {
    id: 'interaction-feedback',
    stage: 3,
    name: '模型 3 · 交互反馈',
    shortName: '交互反馈',
    responsibility: '结合逐帧结果和步骤输出，生成具体文字反馈并记录差别。',
    defaultEndpoint: '/api/models/interaction-feedback',
    inputs: ['逐帧结果', '步骤输出', '用户交互信息'],
    outputs: ['文字反馈', '差异记录', '交互过程记录'],
    workspaceTitle: '交互反馈界面',
    workspaceZones: ['步骤上下文', '文字反馈', '标准差异记录'],
  },
  {
    id: 'teaching-evaluation',
    stage: 4,
    name: '模型 4 · 教学评价',
    shortName: '教学评价',
    responsibility: '按教学大纲提示词分析感知输出与交互过程，形成最终评价。',
    defaultEndpoint: '/api/models/teaching-evaluation',
    inputs: ['感知输出 API', '交互过程', '教学大纲提示词'],
    outputs: ['评价分析', '多维评分', '问题与改进建议'],
    workspaceTitle: '教学评价界面',
    workspaceZones: ['教学大纲提示词', '过程分析', '评价报告'],
  },
];

export function createDefaultModelRuntimeConfigs(): Record<
  ModelSlotId,
  ModelRuntimeConfig
> {
  return MODEL_PIPELINE_SLOTS.reduce(
    (configs, slot) => {
      configs[slot.id] = {
        modelName: '',
        endpoint: slot.defaultEndpoint,
        enabled: false,
        promptReference:
          slot.id === 'teaching-evaluation' ? '当前学科教学大纲' : '',
      };
      return configs;
    },
    {} as Record<ModelSlotId, ModelRuntimeConfig>
  );
}

export function getModelSlotDefinition(
  modelId: string
): ModelSlotDefinition | undefined {
  return MODEL_PIPELINE_SLOTS.find((slot) => slot.id === modelId);
}

export interface FramePerceptionItem {
  frameId: string;
  timestampMs: number;
  actionType: string;
  confidence: number;
  observations: string[];
}

export interface FramePerceptionOutput {
  frames: FramePerceptionItem[];
}

export interface ActionBoundaryItem {
  actionType: string;
  startMs: number;
  endMs: number;
  sourceFrameIds: string[];
  explanation: string;
}

export interface ActionBoundaryOutput {
  perceptionSummary: string;
  actions: ActionBoundaryItem[];
  steps: string[];
}

export interface InteractionFeedbackOutput {
  feedback: string;
  differences: string[];
  interactionLog: string[];
}

export interface TeachingEvaluationInput {
  perception: ActionBoundaryOutput;
  interaction: InteractionFeedbackOutput;
  syllabusPrompt: string;
}

export interface TeachingEvaluationOutput {
  analysis: string;
  scores: Record<string, number>;
  issues: string[];
  suggestions: string[];
}
