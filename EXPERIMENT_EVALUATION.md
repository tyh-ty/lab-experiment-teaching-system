# 按实验步骤评价：产品与实现约定

## 2026-12-01：五项剩余实验独立盲测补齐与色谱主模型升级

- 完成原本缺少独立新拍摄者测试的 5 项实验补测（每项 3 位独立 UP 主、每条 20 帧盲标，产物与完整来源记录见 `output/independent-five-20261201/REPORT.md`）：
  - `chromatography`（3 条新拍摄者）：旧默认 `v3_dino_mstcn2` WinAcc `50.00%` / MacF1 `47.12%` → **`universal-v5`（Viterbi）WinAcc `73.33%`（+23.33pp）/ MacF1 `64.44%`（+17.32pp）/ 步骤对齐 `100%`**；已将 `chromatography` 纳入 `backend/experiment_inference.py` 的 `UNIVERSAL_V5_EXPERIMENTS`（开启 `LAB_ENABLE_SPECIALISTS=1` 自动生效，设 `LAB_UNIVERSAL_V5_MODEL=off` 一键回滚）。
  - `planaria_cutting`（3 条新拍摄者，已剔除非真实实验的油泥视频 `BV1jD421L796` 并替换为 `BV1pmmxBAE9c`）：`v3_dino_mstcn2` WinAcc `88.33%` / MacF1 `73.33%` / 步骤对齐 `100%`（显著优于 `universal-v5` 的 `38.33%`，保留默认路由）。
  - `alum_preparation`（3 条新拍摄者）：`v3_dino_mstcn2` WinAcc `46.67%` / MacF1 `31.50%` / 步骤对齐 `66.67%`（优于 `universal-v5` 的 `41.67%`，保留默认路由）。
  - `hydra_acid`（3 条新拍摄者）：`v3_dino_mstcn2` WinAcc `41.67%` / MacF1 `25.35%` / 步骤对齐 `88.89%`（优于 `universal-v5` 的 `35.00%`，保留默认路由）。
  - `hydra_anesthesia`（0 条）：B 站与 YouTube 12 组中英文关键词均无公开实拍录像，如实留空待实验室自拍补采。

---

## 2026-11-28：多实验专项模型、6.1× GPU 加速与一键启停开关

在保持通用 MS-TCN++ 作为兜底基线的前提下，系统新增 4 个原子化打包并通过 SHA-256 校验的专项动作模型包（另加默认启用的 `mechanics` 单摆 Round-5 融合专项，共覆盖 8 项核心实验），并将全 19 项实验推理切换为单遍 GPU 流水线 + GPU RTMW 手部检测（102.6 秒未缓存视频端到端耗时从 `229s` 降至 `37.35s`，约 **6.1×** 提速）。

### 专项模型清单与离线盲测参考（独立于单次视频得分）

| 专项包目录 | 覆盖实验 ID | 单项开关环境变量（启用值） | 离线未见视频核心指标 |
| :--- | :--- | :--- | :--- |
| `backend/models/electricity-real33-b3d400-joint/` | `electricity` | `LAB_ELECTRICITY_MODEL=real33_joint_w20` | Blind v1（5 条）：WinAcc `79.77%`、接线 F1 `89.88%`、调节 F1 `53.02%`；Blind v2（3 条）：WinAcc `78.56%`、步骤对齐 `100%` |
| `backend/models/physics-force-specialist/` | `parallelogram`, `hooke_spring` | `LAB_PHYSICS_FORCE_MODEL=wave3c_heads` | 旧版 3 条盲测参考（保留作一键回滚） |
| `backend/models/physics-force-v5-wave5/` | `parallelogram`, `hooke_spring` | `LAB_PHYSICS_FORCE_MODEL=wave5_v5`（`start-demo.cmd` 默认启用） | Wave 5 实拍 + 400 条 Blender 3D 仿真（每项 200 条）联合训练（四模态 + V-JEPA 2，0-diff 校验通过）；`parallelogram`（`confirm_v2`）：WinAcc `77.35%`、MacF1 `75.52%`、步骤对齐 `100%`、`F1@0.25 63.41%`、`F1@0.50 48.78%`；`hooke_spring`（`wave1_blind`）：WinAcc `83.97%`、步骤对齐 `77.78%`、`F1@0.25 77.97%`（`confirm_v2` 步骤对齐 `83.33%`、`F1@0.50 30.77%`） |
| `backend/models/wetlab-specialist/` | `dna`, `thermodynamics`, `titration` | `LAB_WETLAB_MODEL=wave2_heads` | 旧版 2 条盲测参考（已由下方 Wave 4 四模态 + V-JEPA 2 专项包取代，保留作一键回滚） |
| `backend/models/wetlab-v5-wave4/` | `dna`, `thermodynamics`, `titration` | `LAB_WETLAB_MODEL=wave4_v5`（`start-demo.cmd` 默认启用） | Wave 4 新增 48 条独立 UP 主实拍（共 59 条湿实验训练集），0-diff 一致性校验通过；`confirm_v2`：`thermodynamics` WinAcc `63.83%` / GrdStp `83.33%` / `F1@0.50 47.37%`；`dna` WinAcc `56.72%` / GrdStp `76.00%` / `F1@0.50 44.44%`（`wave2_blind` WinAcc `66.25%` / GrdStp `90.00%`）；`titration` `wave2_blind` WinAcc `78.84%` / GrdStp `87.50%`（`confirm_v2` GrdStp `87.50%`） |
| `backend/models/microscope-specialist/` | `microscope` | `LAB_MICROSCOPE_MODEL=wave3_heads` | 旧版 2 条盲测参考（保留作一键回滚） |
| `backend/models/microscope-v5-wave5/` | `microscope` | `LAB_MICROSCOPE_MODEL=wave5_v5`（`start-demo.cmd` 默认启用） | Wave 5 实拍（19 条）+ 200 条 Blender 3D 仿真联合训练（四模态 + V-JEPA 2，0-diff 校验通过）；`confirm_v2`：WinAcc `72.24%`、MacF1 `54.70%`、步骤对齐 `90.00%`、`F1@0.25 74.19%`、`F1@0.50 54.84%`、`Edit 79.50%`（`wave3_blind` 步骤对齐 `100%`、`F1@0.50 56.00%`） |
| `backend/models/optics-v5-wave6/` | `optics` | `LAB_OPTICS_MODEL=wave6_v5`（`start-demo.cmd` 默认启用） | Wave 6 实拍 + 200 条 Blender 3D 光学插针仿真联合训练（四模态 + V-JEPA 2，0-diff 校验通过）；`wave3_blind`：WinAcc `68.83%`、MacF1 `54.80%`、步骤对齐 `100%`、`F1@0.50 30.77%` |
| `backend/models/chem-v5-wave7/` | `redox`, `organic`, `precipitation` | `LAB_CHEM_MODEL=wave7_v5`（`start-demo.cmd` 默认启用） | Wave 7 扩采至 64 条化学实拍（四模态 + V-JEPA 2，0-diff 校验通过）；`organic` WinAcc `62.21%` / `F1@0.50 31.82%`；`precipitation` WinAcc `72.45%` / `Edit 70.00%`；`redox` 步骤对齐 `100%` / `F1@0.50 23.08%` |
| `backend/models/bio-v5-wave7/` | `enzyme`, `cell` | `LAB_BIO_MODEL=wave7_v5`（`start-demo.cmd` 默认启用） | Wave 7 扩采至 26 条生物实拍（四模态 + V-JEPA 2，0-diff 校验通过）；`enzyme` WinAcc `76.14%` / 步骤对齐 `87.50%` / `F1@0.25 66.67%` / `F1@0.50 60.00%`；`cell` WinAcc `71.70%` / `F1@0.25 66.67%` / `F1@0.50 50.98%` / `Edit 63.33%` |

### 路由优先级、动态提示与回退开关

- **严格三层优先级**：`单项显式配置（LAB_*_MODEL）` → `总开关 LAB_ENABLE_SPECIALISTS=1` → `默认 universal`（生产环境默认关闭；本地 `start-demo.cmd` 默认注入 `LAB_ENABLE_SPECIALISTS=1`）。
  - 在 20 条全新独立 UP 主确认集（`confirm_v2`）上，`parallelogram`（`F1@0.50 20.8%→40.0%`）、`thermodynamics`（6 项全涨，`GrdStp 58.3%→75.0%`）、`dna`（`GrdStp 60.0%→72.0%`，`F1@0.50 -2.14pp`）、`titration`（`GrdStp 62.5%→87.5%`，`Edit -7.46pp`）、`microscope`（`GrdStp 80.0%→85.0%`，`Edit -6.72pp`）均保持正向步骤对齐；`hooke_spring` 虽然 `F1@0.50` 从 `15.4%` 涨至 `35.9%`，但 `GrdStp` 出现 `66.7%→50.0%` 波动，因此 `LAB_ENABLE_SPECIALISTS=1` 默认不自动开启 `hooke_spring`（需显式设 `LAB_HOOKE_SPRING_MODEL=wave3c_heads` 或 `LAB_PHYSICS_FORCE_MODEL=wave3c_heads` 单独启用）。
  - 任意单项显式设为 `universal`（或 `0`/`off`）即可单独回滚该项；非法值或权重包不完整时自动安全回退 `universal` 并记日志。
- **其余实验零干扰**：`cell`、`optics`、`enzyme`、`organic`、`precipitation`、`redox` 及生化 5 项均不受上述开关影响，保持原通用模型。
- **界面参考指标跟随实际运行模型**：`backend/experiment_inference.py` 在 `modelInfo` 中写入实际命中的 `specialistModelId` 与 `decoder`，`backend/experiment_evaluation.py` 据此从对应 `DEPLOYMENT.json` 读取离线评测参考；回退通用模型时自动显示通用说明。
- **推理加速回退开关**：如需对比旧路径，可设 `LAB_FAST_SINGLE_PASS=0`（关闭单遍解码）或 `LAB_HAND_BOX_BACKEND=mediapipe`（回退 CPU MediaPipe 手部检测）。

验证命令：

```powershell
.\.venv-vla\Scripts\pytest.exe -q backend/test_specialist_master_switch.py backend/test_microscope_routing.py backend/test_physics_force_routing.py backend/test_wetlab_routing.py backend/test_electricity_routing.py backend/test_experiment_evaluation.py
```

---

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
