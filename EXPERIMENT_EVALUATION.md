# 按实验步骤评价：产品与实现约定

## 2026-10-31：恢复模型自动评分（当前行为）

用户要求恢复模型评分。支持的实验提交后直接识别视频并计算步骤分数、顺序扣分和总分，不再以教师逐项确认为出分条件。人工改分保留为可选功能。

- 单摆（`mechanics`）调用本地 `ActionRecognizer`，将独立识别的动作片段交给评分器；五项为测量摆长 25 分、测量摆球直径 25 分、释放计时 20 分、观察计时 20 分、记录数据 10 分。
- 已识别的相关动作累计达到 1 秒，该项得满分；模型可识别但未发现可靠片段的步骤记 0 分；检测到错序每项扣 5 分。模型无法识别的步骤不计入分母，已评项目折算为 100 分。
- 缺模型、推理失败或全无有效动作时不生成虚构分数，显示具体原因；任务消息不会声称自动打分成功。
- 新结果使用 `experiment-auto-score-v2`，并标记 `scoringMode: automatic`。旧人工评分结果保留历史记录，页面提供“使用模型重新评分”，直接使用同一视频提交新任务。新分析若收到旧后端的人工流程结果，将明确提示重启后端。
- 仍需区分动作识别与操作质量：小摆角、周期数及计算正确性并非当前模型直接输出。现有模型能力与准确率没有因恢复评分而改变。

验证：`python -m pytest backend/test_model_scoring_mode.py backend/test_experiment_evaluation.py backend/test_experiment_api.py backend/test_experiment_reviews.py -q`；前端 `node --import tsx --test tests/restore-model-scoring.test.tsx tests/experiment-evaluation.test.ts tests/experiment-evaluation-view.test.tsx tests/analyze-score-defaults.test.ts`。服务启动后，`python tools/test_model_scoring_restore_ui.py` 验证真实上传、模型评分、视频回看、刷新恢复及手机宽度。产物位于 `output/restore-model-scoring/`。

以下为 2026-10-27 人工评分版本的历史实现说明；与本节冲突时以本节为准。

本轮方向由用户于 2026-10-27 确认：系统评价所选实验的步骤及完成质量，动作识别必须服务于实验评价。

## 当前已实现的用户流程

选择实验 → 上传/录制视频 → 提取相关动作证据 → 按所选实验的评分项回看 → 教师逐步确认分数 → 保存并汇总。

- 新增制作明矾、酸对水螅的影响、硫酸镁麻醉水螅、切割涡虫、色谱五个入口，使用各自的步骤、评分项与满分权重，合计 100 分。
- 这些步骤与权重是明确标注的草案，保存前要求教师核对；它们不是已取得教师验收的统一评分标准。
- 五种实验可调用现有 RGB＋骨架＋历史/局部画面动作候选，从完整上传视频生成时间证据。该接入不更换候选权重、不重新训练；动作预测不直接等同于规范操作或实验成功。
- 原有预置实验和自定义实验沿用各自步骤，当前由教师结合视频评分；不会将生化动作类别直接套成物理实验步骤。
- 教师可以保存部分评分。未评分项显示待复核；只有全部步骤都有已确认分数时才显示总分。确认的 0 分与无法判断严格区分。
- 视频中候选动作先独立识别，再关联实验评分项。与所选实验不相符的候选单独列出，疑似错序保留原时间供复核，均不自动扣分。
- 表情与安全线索继续显示，不直接换算成步骤成绩。
- 最近一次任务编号和视频地址保存在浏览器中。刷新后进入该学科的“实验分析”，可点“恢复上次实验评价”；后台恢复的是同一个任务及已保存评分，不会重新分析或新建任务。

## 评分约束

1. 每项必须有稳定 stepId、满分、实验相关质量检查项和原始视频证据（若有）。
2. 动作候选只提供可回看的线索，不自动确认整步完成。原料身份、用量、结果、纯度等无直接可验证观测的内容由教师判断。
3. 未观察到不等于漏做；不确定不按 0 分处理，也不默认填 70/90 等分数。
4. 已确认部分不归一化为满分。总分是各项确认分数之和；缺少确认时保留总分为空，并显示待复核分值。
5. 人工评分独立存储，不改写原始模型输出文件。每次保存递增版本；旧页面不能覆盖新版本，冲突时可明确选择载入最新已保存评分。
6. 自定义实验必须保留其名称与实际步骤，不能根据步骤文字猜测已完成的动作。

## 主要接口及代码

- `backend/experiment_evaluation.py`：五份实验评分草案、动作证据关联、顺序提示与逐步总分计算。
- `backend/experiment_api.py`：`POST /api/analyze/experiment` 提交任务；`GET /api/analyze/experiment/<taskId>` 查询；`POST /api/analyze/experiment/<taskId>/review` 保存逐步评分。
- `backend/analysis_tasks.py`：原始结果保存为 JSON；人工复核保存在同一 SQLite 的 `analysis_task_reviews` 表中，通过 revision 防止覆盖。
- `backend/experiment_inference.py`：串行调用提取与预测进程，避免多个任务争用模型；错误明确记录，评分表仍可供教师使用。
- `ml/predict_experiment_video.py`：不读取动作标注的整视频推理。使用真实解码时间戳并归一化视频起点；证据回看链接指向实际观测上下文，决策时段单独保留。
- `frontend/src/app/api/analyze/route.ts`：带 typeId 的页面请求走实验评价接口；没有 typeId 的旧请求保留兼容路径。
- `frontend/src/app/api/analysis-tasks/[taskId]/route.ts`：同源任务恢复和评分保存代理。
- `frontend/src/app/api/uploaded-videos/[fileName]/route.ts`：读取服务启动后上传的视频，支持 HTTP Range 回看与跳转；不依赖生产服务启动时的 public 文件索引。
- `frontend/src/components/panels/experiment-evaluation-view.tsx`：逐步评分、检查项、证据回看及冲突处理。

任务的提取画面与特征位于 `backend/output/experiment-inference/<taskId>/`。当前没有自动清理策略；备份或迁移时应保留整个 `backend/output/`，并保留 `frontend/public/uploads/` 中的视频。

## 本机模型与运行环境

默认候选为 `output/action-context-20261027-v1/candidate/`，可以用 `LAB_ACTION_CANDIDATE` 指定完整候选包。

姿态/手部提取使用后端的 Python；Torch 推理默认使用 `.venv-vla`，也可用 `LAB_ACTION_PYTHON` 指定。提取保持旧骨架模型的五类器材输入通道及原检测器，不擅自用化学检测类别替换原输入语义。缺模型、依赖、无效时间戳或不支持的采样条件会明确降为人工步骤评价。

当前候选需要约 3.2 秒以上、至少 10 FPS 且有可靠递增解码时间戳的视频。实际识别仅从具有完整历史的窗口开始，未分类的开头不会自动计成已完成步骤。长视频处理可能较慢，任务可以从同一个编号恢复。

## 验证与证据

在根目录执行：

```powershell
python -m pytest backend/test_experiment_evaluation.py backend/test_experiment_reviews.py backend/test_experiment_api.py backend/test_analysis_tasks.py backend/test_analysis_task_persistence.py -q
.\.venv-vla\Scripts\python.exe -m pytest ml/test_predict_experiment_video.py ml/test_real_lab_training.py ml/test_continue_real_action_model.py ml/test_finetune_real_action_model.py -q
```

在 frontend 目录执行：

```powershell
node --import tsx --test tests/experiment-evaluation.test.ts tests/analyze-score-defaults.test.ts tests/uploaded-video.test.ts
node node_modules/typescript/bin/tsc -p tsconfig.json --noEmit --incremental false
node node_modules/eslint/bin/eslint.js . --quiet
```

运行前后端后可用 `python tools/test_experiment_evaluation_ui.py` 执行真实上传、零分保存、刷新恢复、手机宽度及真实模型运行验证；先准备脚本要求的 `output/experiment-evaluation-verification/smoke.webm`（约 7 秒有效视频）。这项检查验证工作流，不能当作动作准确率评测。

本轮浏览器产物：`output/experiment-evaluation-verification/live-ui-result.json` 与相邻截图。已对齐称量窗口的整视频预测模块重跑与原候选输出一致（0.697663），这是推理一致性证据，不是新增独立测试。

2026-10-27 本机验收：后端 38 项、模型/训练回归 55 项、前端 7 项，共 100 项测试通过；评分、任务与复核核心覆盖率 91%。Next 生产构建、服务端打包、TypeScript、ESLint、Ruff 通过。生产模式下实际完成新视频上传、教师逐步零分保存、刷新恢复、手机宽度检查、真实模型推理与视频读取/跳转。Python 与前端审查发现的问题已修正并复查。

## 后续训练必须围绕实验评分项

后续新增视频应同时记录 experimentId、protocolVersion、stepId、真实起止时间、完成/部分/错误/无法判断、操作规范性与教师评分依据。先区分可见动作和实验结果，再训练步骤完成度与质量判定；未拍到的项目保持未知。

保留不同操作者、独立实验批次作为测试。分别报告每种实验的步骤匹配、遗漏/错序、评分与教师的一致性；现有 84.27% 仍只是既有开发短片段的动作分类结果。当前没有新的自动评分准确率或全实验覆盖率结论。

当前开放项：教师确认/调整每种实验的正式评分标准、独立新视频验证、规范操作质量标签与自动评分验收。这些不阻止当前证据辅助与教师评分流程使用。
