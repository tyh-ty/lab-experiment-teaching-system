# 项目上下文

### 版本技术栈

- **Framework**: Next.js 16 (App Router)
- **Core**: React 19
- **Language**: TypeScript 5
- **UI 组件**: shadcn/ui (基于 Radix UI)
- **Styling**: Tailwind CSS 4

## 项目概述与当前架构

面向物理、化学、生物实验视频的分析 Demo。完整说明见项目根目录 `使用说明.md`，前端启动及接口见 `frontend/README.md`。以主目录实际代码为准，不将历史语义动作管线视为当前实现。

- 页面在 src/app/，业务框架为 src/components/experiment-app.tsx，panels/ 包含分析、管理、模型管线、情绪图表、设置。
- src/lib/experiment-config.ts 保存实验配置；system-settings.ts 负责设置归一化。
- /api/upload 将视频写入 public/uploads；仍有旧 E: 复制逻辑和 videoPath 返回字段，但页面分析仅使用 videoUrl。
- /api/analyze 带 typeId 的页面请求走 Flask /api/analyze/experiment，按所选实验生成步骤评分表，再轮询任务并以 SSE 返回。无 typeId 的历史请求保留旧语义关键帧接口。
- 制作明矾、水螅酸影响、水螅麻醉、涡虫切割、色谱具有独立实验评分草案，可调用现有动作候选提供证据；动作不自动判为规范完成，逐步分数由教师确认。其他实验保留其真实步骤供人工复核；证据不足不填分、不自动扣分。具体约定见根目录 EXPERIMENT_EVALUATION.md。推理在 Python 后端运行，主链路不使用 S3、Coze LLM 或 FrameExtractorClient。
- 实验管理调用后端 /api/experiments/custom，数据保存在 SQLite；浏览器 userId 不构成身份认证。
- 任务初始化与兼容任务接口在 backend/task_api.py，可独立导入测试，不初始化视觉模型；worker 仍在原模块，通过参数注入。
- 分析任务通过 backend/analysis_tasks.py 写入 backend/output/analysis-tasks.sqlite3，完整结果保存到相邻 task-results/。重启时 pending/processing 标为 interrupted，前端发送 error SSE 并提示重试，不自动恢复执行。保留现有已删除的 task_store.py 和动作评分模块状态。
- 人工评分单独保存在 analysis_task_reviews 表，revision 防止旧页面覆盖。浏览器记录最近任务并提供恢复入口；不要改写模型原始结果或把待复核转换为 0/默认高分。新步骤评价 UI 在 experiment-evaluation-view.tsx。
- 2026-10-31 用户明确要求恢复模型评分：单摆及已支持的五种生化实验自动计算步骤分数与总分，教师改分可选；当前行为以 EXPERIMENT_EVALUATION.md 顶部说明为准，覆盖上文历史人工评分限制。单摆通过 action_recognition.py、action_pipeline.py 运行本地模型；这些已恢复文件应保留。旧人工结果提供原视频重新评分入口，不直接修改历史结果。
- 完整系统从根目录 start-demo.cmd/启动系统.cmd 启动；frontend/start-system.cmd 只启动前端。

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

- 任务结果损坏返回 error JSON；错误写入重试后仍失败时，查询优先进程内失败记录。手动保留期清理脚本为 backend/cleanup_analysis_tasks.py，默认 dry-run，只有 --apply 执行删除，不自动运行。
