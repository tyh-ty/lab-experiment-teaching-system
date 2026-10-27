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
        keySteps: ['固定白纸并描出橡皮条结点O', '双测力计拉橡皮条至O点', '记录两个分力的大小和方向', '单测力计拉橡皮条回O点', '记录合力大小和方向', '绘制力的平行四边形图示'],
      },
      {
        id: 'hooke_spring',
        name: '探究弹簧弹力与形变量的关系',
        description: '弹簧挂尺加槽码，探究弹力与形变量的关系（胡克定律）',
        keySteps: ['竖直固定刻度尺并悬挂弹簧', '对齐零刻度线', '挂初始底码并等待静止', '逐次叠加槽码', '每次等待静止后记录读数', '整理数据验证胡克定律'],
      },
      {
        id: 'mechanics',
        name: '力学实验 - 单摆周期测量',
        description: '测量单摆周期并验证周期与摆长的关系',
        keySteps: ['固定支架并悬挂摆球', '测量摆线长度', '将摆球拉至小角度 (<5°)', '释放摆球并计时', '记录30次以上周期', '计算重力加速度'],
      },
      {
        id: 'electricity',
        name: '电学实验 - 电路连接与测量',
        description: '使用万用表测量电压、电流并验证欧姆定律',
        keySteps: ['检查器材完整性', '按电路图连接电路', '检查连线正确性', '闭合开关前确认量程', '读取并记录数据', '断开电路并整理器材'],
      },
      {
        id: 'optics',
        name: '光学实验 - 折射率测量',
        description: '利用折射定律测量玻璃砖的折射率',
        keySteps: ['放置玻璃砖并描边', '确定入射光线', '确定出射光线', '移除玻璃砖并连线', '测量入射角和折射角', '计算折射率'],
      },
      {
        id: 'thermodynamics',
        name: '热学实验 - 比热容测量',
        description: '利用混合法测量金属的比热容',
        keySteps: ['加热金属块至沸腾', '记录加热温度', '量热器中倒入冷水', '测量冷水质量和温度', '放入金属块并搅拌', '记录混合后温度'],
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
        keySteps: ['检查滴定管并排气泡', '装入标准溶液并调零', '量取待测液于锥形瓶', '加入指示剂', '匀速滴定接近终点', '半滴操作至终点', '记录数据'],
      },
      {
        id: 'redox',
        name: '氧化还原反应',
        description: '观察并记录氧化还原反应现象',
        keySteps: ['穿戴防护装备', '量取试剂', '按顺序加入反应物', '观察颜色变化', '记录反应现象', '处理废液'],
      },
      {
        id: 'precipitation',
        name: '沉淀反应实验',
        description: '通过沉淀反应鉴定离子',
        keySteps: ['准备试管和试剂', '加入待测溶液', '滴加沉淀剂', '观察沉淀颜色和形态', '验证沉淀性质', '清洗和整理'],
      },
      {
        id: 'organic',
        name: '有机合成实验 - 乙酸乙酯制备',
        description: '通过酯化反应制备乙酸乙酯',
        keySteps: ['组装反应装置', '加入乙醇和乙酸', '加入浓硫酸催化剂', '加热反应', '收集产物', '分离提纯', '称量产物'],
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
        keySteps: ['取镜安放', '对光调节', '放置玻片标本', '低倍镜观察', '高倍镜观察', '绘制细胞图', '整理归位'],
      },
      {
        id: 'dna',
        name: 'DNA提取实验',
        description: '从植物组织中提取DNA',
        keySteps: ['研磨植物组织', '加入裂解液', '水浴加热', '过滤分离', '加入冷乙醇', '收集DNA沉淀', '观察记录'],
      },
      {
        id: 'cell',
        name: '质壁分离与复原',
        description: '观察植物细胞的质壁分离及复原现象',
        keySteps: ['制作洋葱表皮临时装片', '低倍镜观察正常细胞', '滴加高浓度蔗糖溶液', '观察质壁分离现象', '滴加清水', '观察质壁分离复原'],
      },
      {
        id: 'enzyme',
        name: '酶活性实验 - 探究温度影响',
        description: '探究温度对酶活性的影响',
        keySteps: ['准备试管和试剂', '设置温度梯度', '加入酶溶液', '加入底物', '计时观察', '记录反应速率', '数据分析'],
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
  overallScore: number;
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
