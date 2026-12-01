export type SubjectId = 'physics' | 'chemistry' | 'biology';

export interface ExperimentType {
  id: string;
  name: string;
  description: string;
  keySteps: string[];
}

export interface SubjectConfig {
  id: SubjectId;
  name: string;
  shortName: string;
  description: string;
  colorVar: string;
  colorClass: string;
  colorBg: string;
  colorBorder: string;
  colorText: string;
  colorRing: string;
  icon: string;
  types: ExperimentType[];
}

export const SUBJECT_CONFIGS: Record<SubjectId, SubjectConfig> = {
  physics: {
    id: 'physics',
    name: '物理实验',
    shortName: '物理',
    description: '涵盖力学、电学、光学、热学等经典物理实验的智能识别与评价',
    colorVar: '221.2 83.2 53.3%',
    colorClass: 'text-blue-600',
    colorBg: 'bg-blue-50',
    colorBorder: 'border-blue-200',
    colorText: 'text-blue-700',
    colorRing: 'ring-blue-500',
    icon: 'Atom',
    types: [
      {
        id: 'parallelogram',
        name: '验证力的平行四边形定则',
        description: '用两个弹簧测力计拉橡皮条，测合力验证平行四边形定则',
        keySteps: ['固定白纸与橡皮条', '用测力计把橡皮条拉到结点', '记录并绘制力的图示'],
      },
      {
        id: 'hooke_spring',
        name: '探究弹簧弹力与形变量的关系',
        description: '弹簧挂尺加槽码，探究弹力与形变量的关系（胡克定律）',
        keySteps: ['安装弹簧与刻度尺', '逐次挂上槽码', '读数并记录'],
      },
      {
        id: 'mechanics',
        name: '力学实验 - 单摆周期测量',
        description: '测量单摆周期并验证周期与摆长的关系',
        keySteps: ['测量摆长', '测量摆球直径', '释放摆球并开始计时', '观察摆动并累计计时', '记录实验数据'],
      },
      {
        id: 'electricity',
        name: '电学实验 - 电路连接与测量',
        description: '使用万用表测量电压、电流并验证欧姆定律',
        keySteps: ['连接电路', '调节仪器', '读取电表数据', '记录数据'],
      },
      {
        id: 'optics',
        name: '光学实验 - 折射率测量',
        description: '利用折射定律测量玻璃砖的折射率',
        keySteps: ['放置玻璃砖', '插针确定光线', '连线测角并计算'],
      },
      {
        id: 'thermodynamics',
        name: '热学实验 - 比热容测量',
        description: '利用混合法测量金属的比热容',
        keySteps: ['称量样品和水', '加热样品', '倒入量热器混合', '读取温度'],
      },
    ],
  },
  chemistry: {
    id: 'chemistry',
    name: '化学实验',
    shortName: '化学',
    description: '涵盖滴定、氧化还原、沉淀反应等化学实验操作的智能识别与评价',
    colorVar: '142.1 76.2 36.3%',
    colorClass: 'text-green-600',
    colorBg: 'bg-green-50',
    colorBorder: 'border-green-200',
    colorText: 'text-green-700',
    colorRing: 'ring-green-500',
    icon: 'FlaskConical',
    types: [
      {
        id: 'alum_preparation', name: '制作明矾',
        description: '按明矾实验步骤回看称量、加热、过滤等证据，逐步复核评分',
        keySteps: ['原料称量', '加液与搅拌', '加热相关操作', '过滤与分离', '试纸操作与结果记录', '固体收集与转移', '实验数据与结果记录'],
      },
      {
        id: 'chromatography', name: '色谱实验',
        description: '结合色谱柱、薄层板及结果记录进行步骤评价',
        keySteps: ['样品与装置准备', '色谱柱相关操作', '薄层板相关操作', '分离结果与记录'],
      },
      {
        id: 'titration',
        name: '酸碱中和滴定',
        description: '使用标准溶液滴定未知浓度的酸/碱溶液',
        keySteps: ['准备滴定管与待测液', '进行滴定', '读取刻度', '记录数据'],
      },
      {
        id: 'redox',
        name: '氧化还原反应',
        description: '观察并记录氧化还原反应现象',
        keySteps: ['量取并加入试剂', '观察反应现象', '记录现象'],
      },
      {
        id: 'precipitation',
        name: '沉淀反应实验',
        description: '通过沉淀反应鉴定离子',
        keySteps: ['加入溶液', '观察沉淀', '过滤分离'],
      },
      {
        id: 'organic',
        name: '有机合成实验 - 乙酸乙酯制备',
        description: '通过酯化反应制备乙酸乙酯',
        keySteps: ['组装与操作装置', '加入反应物', '加热反应', '观察与收集产物'],
      },
    ],
  },
  biology: {
    id: 'biology',
    name: '生物实验',
    shortName: '生物',
    description: '涵盖显微镜操作、DNA提取、细胞观察等生物实验的智能识别与评价',
    colorVar: '173.4 80.4 40%',
    colorClass: 'text-teal-600',
    colorBg: 'bg-teal-50',
    colorBorder: 'border-teal-200',
    colorText: 'text-teal-700',
    colorRing: 'ring-teal-500',
    icon: 'Microscope',
    types: [
      {
        id: 'hydra_acid', name: '探究酸对水螅的影响',
        description: '按取样滴加、显微观察及现象记录逐步评价',
        keySteps: ['材料与装片准备', '取样与滴加', '显微镜下观察', '现象与对照记录'],
      },
      {
        id: 'hydra_anesthesia', name: '利用硫酸镁粉末麻醉水螅',
        description: '回看样本操作、显微观察及状态记录，麻醉结果由教师复核',
        keySteps: ['样本与试剂准备', '样本与工具操作', '显微镜下观察', '状态判断与记录'],
      },
      {
        id: 'planaria_cutting', name: '切割涡虫',
        description: '按工具准备、切割操作、样本观察与记录逐步评价',
        keySteps: ['材料与工具准备', '切割相关操作', '切割后样本观察', '结果记录与整理'],
      },
      {
        id: 'microscope',
        name: '显微镜操作 - 细胞观察',
        description: '使用显微镜观察洋葱表皮细胞',
        keySteps: ['取镜与放置玻片', '调节并观察', '显微图像', '绘图记录'],
      },
      {
        id: 'dna',
        name: 'DNA提取实验',
        description: '从植物组织中提取DNA',
        keySteps: ['研磨与混合', '加入试剂', '过滤分离', '水浴加热', '观察结果'],
      },
      {
        id: 'cell',
        name: '植物细胞质壁分离及复原',
        description: '观察植物细胞的质壁分离及复原现象',
        keySteps: ['制作临时装片', '滴加溶液', '显微镜操作', '观察分离和复原现象'],
      },
      {
        id: 'enzyme',
        name: '探究温度对酶活性的影响',
        description: '探究温度对酶活性的影响',
        keySteps: ['加入酶和底物', '控制温度', '操作试管', '观察并记录'],
      },
    ],
  },
};

export function getSubjectConfig(subject: string): SubjectConfig | undefined {
  return SUBJECT_CONFIGS[subject as SubjectId];
}

export function isValidSubject(subject: string): boolean {
  return subject in SUBJECT_CONFIGS;
}

export interface AnalysisResult {
  overallScore: number | null;
  completenessScore: number;
  complianceScore: number;
  operationScore: number;
  safetyScore: number;
  recognizedActions: {
    time: string;
    action: string;
    status: 'correct' | 'warning' | 'error';
    detail: string;
  }[];
  completedSteps: string[];
  missingSteps: string[];
  issues: string[];
  suggestions: string[];
  summary: string;
}

export const PREDEFINED_ACTION_TYPES = [
  '准备器材',
  '检查器材',
  '组装器材',
  '连接',
  '取样',
  '测量',
  '计时',
  '倾倒',
  '滴加',
  '搅拌',
  '加热',
  '过滤',
  '观察',
  '记录',
  '清理',
] as const;

export interface ExperimentActionConfig {
  id: string;
  actionType: string;
  minDuration: number;
  maxDuration: number;
  weight: number;
}

export interface ExperimentRecord {
  id: string;
  subject: SubjectId;
  typeId: string;
  typeName: string;
  name: string;
  description: string;
  actions: ExperimentActionConfig[];
  videoUrl?: string;
  score?: number;
  status: 'pending' | 'analyzing' | 'completed' | 'failed';
  createdAt: string;
  updatedAt: string;
}
