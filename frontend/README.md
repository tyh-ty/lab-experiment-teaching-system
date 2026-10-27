# 实验教学系统前端

Next.js 16.1.1 / React 19 / TypeScript 5 / Tailwind CSS 4 / shadcn/ui。

完整运行步骤、模型和评分限制见项目根目录 `使用说明.md`；完整系统从根目录 `启动系统.cmd` 启动。

当前页面按所选实验生成步骤评分表，提供动作候选证据回看、教师逐步评分、持久化保存和上次评价恢复。五种生化实验有动作候选证据支持，其他实验按其真实步骤人工复核。步骤和权重是待教师确认的草案；规则与实现见根目录 `EXPERIMENT_EVALUATION.md`。

## 前端开发

在 frontend/ 下运行 `pnpm install`，再执行 `pnpm exec next dev -p 5000 --turbo`。独立启动前端时，需要另行启动 5001 端口的 Flask 后端才能分析视频。

- `pnpm ts-check`：TypeScript 检查。
- `pnpm lint:build`：ESLint 检查。
- `node --import tsx --test tests/analyze-score-defaults.test.ts`：报告分数默认值回归测试，模拟后端，不加载模型。
- `node --import tsx --test tests/experiment-evaluation.test.ts`：实验身份转发、未知分数、零分和视频路径边界回归。
- package.json 中 dev/build/start 脚本使用 bash，Windows 完整系统优先使用根目录启动入口。

## 目录与接口

- src/app/：首页、physics/chemistry/biology 学科页面。
- src/components/experiment-app.tsx 与 panels/：分析、实验管理、模型管线和设置。
- src/lib/experiment-config.ts：学科和实验步骤；system-settings.ts：设置归一化。
- POST /api/upload：本地文件上传，保存 public/uploads，返回 videoUrl 等字段；旧 E: videoPath 字段不被当前页面使用。
- POST /api/analyze：接收上传视频和 typeId，向 Flask /api/analyze/experiment 提交实验评价任务，以 SSE 返回步骤评价。无 typeId 的旧请求保留原接口。
- GET/POST /api/analysis-tasks/[taskId]：读取同一任务或保存带 revision 的教师逐步评分。
- /api/models/[modelId]：模型管线接口。
- 实验管理直接访问 http://localhost:5001/api/experiments/custom，自定义实验由后端 SQLite 保存，浏览器保存 userId。

当前主链路为本地服务推理，未调用 S3 或 Coze LLM；package.json 中保留相关依赖不代表这些服务参与主分析流程。
