# 实验教学视频分析系统

本说明对应当前工作区。最新按实验步骤评价流程与边界见根目录 EXPERIMENT_EVALUATION.md。

## 环境与启动

- Windows 10/11、Python 3.10+、Node.js 20+，前端使用 pnpm 9+。
- 首次运行可执行项目根目录的 `安装依赖.cmd`，后端依赖列于 `requirements.txt`。
- 双击项目根目录 `启动系统.cmd` 或 `start-demo.cmd`，启动 Flask（5001）和 Next.js（5000），访问 http://localhost:5000。
- `start-demo.cmd --check` 仅检查并显示所选 Python。选择顺序为 LAB_PYTHON、Anaconda/Miniconda、PATH；Python 需能导入 flask、mediapipe、ultralytics、onnxruntime。
- 根目录 `停止系统.cmd` 按端口终止服务，会影响占用 5000/5001 的其他进程。
- 完整推理需要随项目提供 backend/models/ 和 backend/emotion_danger/ 中的本地模型；安装 Python 包不会自动补齐全部权重。

## 功能与数据流

选择物理、化学或生物实验，上传或录制视频，按所选实验的步骤与质量检查项回看证据、由教师逐步确认并保存分数。新增五种生化实验的动作候选证据支持；其他实验保留各自步骤进行人工复核。摄像头模式先录制，再提交分析。

视频通过 Next.js `/api/upload` 写入 `frontend/public/uploads/`（接口上限 1GB）；页面将 videoUrl 交给 `/api/analyze`，由它解析为上传目录内的本地路径；带 typeId 的页面请求提交 Flask `/api/analyze/experiment`。Next.js 每 2 秒轮询后端，再以 SSE 推送进度、任务编号和实验步骤评分表。前后端需要能访问同一份本地视频。

当前上传接口还尝试复制到旧 E: 目录，返回的 videoPath 也指向该旧目录，复制错误会被忽略。页面主流程不使用此字段，分析接口根据 videoUrl 读取 public/uploads 中的文件。

主分析链路使用本地 MediaPipe 姿态/手部和 YOLO 器材检测，不依赖 S3、Coze 或 LLM。视频会上传到本机 Next.js 服务，再由 Python 后端读取；并非浏览器内推理。

## 评分机制与限制

当前页面使用实验专属评分草案，提供步骤满分、质量检查项、候选视频证据与顺序提示。动作候选不直接确认规范完成，分数由教师逐项复核；未知项留空，全部步骤评分后才汇总总分。人工评分保存在独立的 analysis_task_reviews 表，版本号防止覆盖。无 typeId 的历史请求仍保留旧规则评分和弹簧/平行四边形状态机兼容路径，不能将其分数当作已验证的语义识别效果。

情绪模块输出七类表情候选及不确定状态，结合面部动作和短时历史作细化；安全模块提供手套/饮料、姿态和危险行为结果。表情候选不等于心理状态诊断。

自定义实验通过后端 API 保存到 SQLite experiments.db，按客户端传入 userId 区分；这不等于完整身份认证。分析任务元数据保存在 backend/output/analysis-tasks.sqlite3（独立任务库），完整结果 JSON 原子写入同目录 task-results/；数据库只保存结果文件名。已完成和出错的任务重启后可按 taskId 查询；重启时 pending/processing 标为 interrupted，提示重新提交，不自动恢复推理。前端收到 interrupted 会停止轮询并提示重试。浏览器保存各学科最近任务编号，刷新后可在“实验分析”中恢复上次任务与评分；当前没有完整历史任务列表。

## 代码位置与排查

- frontend/src/components/panels/analysis-panel.tsx：上传/录制、发起分析、展示报告。
- frontend/src/app/api/analyze/route.ts：异步任务轮询及 SSE 报告转换。
- backend/backend_api.py：模型初始化、规则评分、任务 API、自定义实验 CRUD。
- backend/emotion_safety.py：情绪与安全推理。
- ml/：训练和评估脚本，不是主服务入口。

后端初始 E: 模型/项目路径不存在时，会回退到 backend/models/skeleton_models 和 backend/，器材权重再回退到 backend/models/。检查服务可访问 http://localhost:5001/api/health。新实验评价请求轮询最长约 28 分钟，路由 maxDuration 为 1800 秒，实际平台仍可能施加更短限制；任务结果与评分可通过同一任务编号恢复。

## 任务持久化运维

任务存储适用于当前单进程 Flask 服务，启动时只做一次中断标记，不支持多个服务进程共用任务库同时执行。SQLite 使用 WAL、每次操作独立连接及进程内锁；进度最多每秒持久化一次，状态、阶段消息和最终结果立即保存。不要在仍有任务运行时手动执行中断恢复。

备份请停止后端后完整复制 backend/output/，不要只复制 sqlite 文件；结果文件丢失或损坏时，任务查询返回 status=error 和“结果文件丢失或损坏”的 JSON，前端立即停止轮询。没有自动清理，任务结果会累积；可按下方手动执行保留期清理。崩溃可能留下未被数据库引用的结果/临时文件。旧内存任务无法迁移，只有本次启用后创建的任务可持久化。视频仍保存在 frontend/public/uploads/，重新提交推理需要原视频。

### 错误写入兜底

worker 写入 error 状态失败时最多尝试 3 次，每次失败记录异常日志；持续失败时，同一服务进程内的任务查询优先返回内存中的 error（提示重试），即使数据库暂时不可读也不会一直显示 processing。此兜底不能代替磁盘持久化；重启后，未成功落盘的 pending/processing 仍会被标为 interrupted。请先解决磁盘空间或数据库 I/O 故障，再提交任务。

### 手动清理任务（默认 30 天）

从项目根目录运行，以下命令默认只预览，输出 mode=dry-run 及候选任务/文件名，不删除：

```powershell
python backend/cleanup_analysis_tasks.py --days 30
```

确认预览后，显式加 --apply 才真正删除；天数必须大于 0，可按需要调整：

```powershell
python backend/cleanup_analysis_tasks.py --days 30 --apply
```

脚本不会自动运行。--db 可指定任务 SQLite 文件，默认 backend/output/analysis-tasks.sqlite3；不存在的数据库会报错，不会创建。建议备份后在维护时段运行，数据库繁忙或文件删除失败会明确报错，稍后可重试。

仅过期 completed/error/interrupted 任务被删除，包含其任务元数据、对应人工评分记录和结果 JSON；保留期按任务更新时间与最后教师评分时间中较新者计算。pending/processing 及仍被保留任务引用的结果始终保留。没有引用且超过保留期的受管 .json/.json.tmp 文件也可清理；近期文件和非受管文件保留。脚本限制路径在 task-results 内，不跟随外部重定向。

执行阶段通过 SQLite 写事务与结果发布互斥，不会把尚在发布中的结果误判为孤立文件；预览不加写锁，执行时会重新计算候选。先提交元数据删除，再删除文件，文件删除失败会留下无引用文件供后续重试，不伪造成功。清理不会删除原视频、自定义实验、模型或 experiment-inference 目录中的推理证据图片；清理后的旧任务编号将返回 404。
