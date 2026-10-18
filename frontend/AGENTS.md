# 项目上下文

### 版本技术栈

- **Framework**: Next.js 16 (App Router)
- **Core**: React 19
- **Language**: TypeScript 5
- **UI 组件**: shadcn/ui (基于 Radix UI)
- **Styling**: Tailwind CSS 4

## 项目概述

面向实验教学的具身感知-交互-评价系统 — AI 视频分析平台。支持化学、物理、生物实验操作的智能识别与评价，提供预录制视频分析和实时摄像头分析两种模式，自动识别关键动作，评估操作规范性与完整性，生成评分报告和改进建议。

## 目录结构

```
├── public/                 # 静态资源
├── scripts/                # 构建与启动脚本
├── src/
│   ├── app/                # 页面路由与布局
│   │   ├── page.tsx        # 首页（系统简介 + 三实验入口）
│   │   ├── physics/        # 物理实验页面
│   │   ├── chemistry/      # 化学实验页面
│   │   ├── biology/        # 生物实验页面
│   │   ├── api/
│   │   │   ├── upload/route.ts   # 视频上传 API (本地 public/uploads)
│   │   │   └── analyze/route.ts  # AI 分析 API (SSE 流式，转发 Flask 后端 :5001)
│   │   ├── layout.tsx      # 根布局
│   │   └── globals.css     # 全局样式 + 动画
│   ├── components/
│   │   ├── experiment-app.tsx         # 实验页面主框架（标签导航）
│   │   ├── panels/
│   │   │   ├── home-panel.tsx         # 实验首页面板
│   │   │   ├── analysis-panel.tsx     # 实验分析面板（上传/摄像头/评估/报告）
│   │   │   ├── manage-panel.tsx       # 实验管理面板（CRUD, localStorage）
│   │   │   └── settings-panel.tsx     # 系统设置面板
│   │   └── ui/              # Shadcn UI 组件库
│   ├── hooks/              # 自定义 Hooks
│   └── lib/
│       ├── utils.ts        # 通用工具函数 (cn)
│       └── experiment-config.ts  # 实验配置（学科/类型/步骤/颜色）
├── DESIGN.md               # 设计规范文件
├── next.config.ts          # Next.js 配置
└── package.json            # 项目依赖管理
```

## API 接口

### POST /api/upload
- 功能：上传视频文件到本地 `public/uploads/`（上限 1GB）
- 输入：`multipart/form-data`，字段 `video` (File)
- 输出：`{ success, videoUrl, videoPath, fileName, fileSize }`

### POST /api/analyze
- 功能：SSE 流式视频分析，提交到 Flask 后端 `/api/analyze/action-steps` 并轮询进度；先识别动作，再聚合步骤、评分
- 输入：`{ videoUrl | videoPath, typeId, keySteps?, customSteps?, analysisConfig? }`
- 输出：SSE 事件流
  - `status` — 进度更新 (progress, message)
  - `result` — 结构化评估报告
  - `error` — 错误信息
  - `done` — 完成信号

## 核心集成

- **分析后端**: `../backend/backend_api.py`（Flask，端口 5001）— MediaPipe 姿态/手部 + YOLO 器材检测（23 类）+ 情绪/安全模型
- **存储**: 上传视频存于 `public/uploads/`；自定义实验存于后端 SQLite `experiments.db`
- **动作评分**: 规则与范围见 `../backend/ACTION_SCORING.md`。当前仅单摆有匹配的语义模型与评分草案；其他实验禁止回退为按预设顺序命名的通用信号评分。`null` 分数必须显示待复核，禁止补默认高分。

## 包管理规范

**仅允许使用 pnpm** 作为包管理器，**严禁使用 npm 或 yarn**。
**常用命令**：
- 安装依赖：`pnpm add <package>`
- 安装开发依赖：`pnpm add -D <package>`
- 安装所有依赖：`pnpm install`
- 移除依赖：`pnpm remove <package>`

## 开发规范

### 编码规范

- 默认按 TypeScript `strict` 心智写代码；优先复用当前作用域已声明的变量、函数、类型和导入，禁止引用未声明标识符或拼错变量名。
- 禁止隐式 `any` 和 `as any`；函数参数、返回值、解构项、事件对象、`catch` 错误在使用前应有明确类型或先完成类型收窄，并清理未使用的变量和导入。

### next.config 配置规范

- 配置的路径不要写死绝对路径，必须使用 path.resolve(__dirname, ...)、import.meta.dirname 或 process.cwd() 动态拼接。

### Hydration 问题防范

1. 严禁在 JSX 渲染逻辑中直接使用 typeof window、Date.now()、Math.random() 等动态数据。**必须使用 'use client' 并配合 useEffect + useState 确保动态内容仅在客户端挂载后渲染**；同时严禁非法 HTML 嵌套（如 <p> 嵌套 <div>）。
2. **禁止使用 head 标签**，优先使用 metadata，详见文档：https://nextjs.org/docs/app/api-reference/functions/generate-metadata
   1. 三方 CSS、字体等资源可在 `globals.css` 中顶部通过 `@import` 引入或使用 next/font
   2. preload, preconnect, dns-prefetch 通过 ReactDOM 的 preload、preconnect、dns-prefetch 方法引入
   3. json-ld 可阅读 https://nextjs.org/docs/app/guides/json-ld

## UI 设计与组件规范 (UI & Styling Standards)

- 模板默认预装核心组件库 `shadcn/ui`，位于`src/components/ui/`目录下
- Next.js 项目**必须默认**采用 shadcn/ui 组件、风格和规范，**除非用户指定用其他的组件和规范。**
