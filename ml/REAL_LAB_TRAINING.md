# 真实实验视频：标注、候选训练与复现

本流程对应用户提供的八段视频：四段制作明矾、酸对水螅的影响、硫酸镁麻醉水螅、切割涡虫，以及包含色谱柱和薄层板的色谱实验。

本轮产物为操作或画面状态分类候选，**不生成学生成绩，不确认实验结果，不替换主服务的规则评分**。标注经过 AI 抽帧复核，尚未由教师逐段确认。

## 数据与标注

`ml/annotations/real-lab-20261026.json` 保存原视频文件名、实验批次分组、用户提供的结果状态、13 类标签的含义及 73 个保留区间。原有 `datasets/alum` 和 `datasets/bio` 草稿没有被覆盖。

- 去除或缩短衣袖遮挡、镜头移开、查看实验单等被误标为操作的区间。
- 明确标注的背景参与训练；未标注区间仍然未知，不自动当作负例。
- 酸的影响为“未拍到”，麻醉效果为“未确认”。涡虫切割成功的依据记录为用户确认；这些结果不是模型的分类目标。
- 过滤、显微镜、色谱柱等类别同时包含器材局部画面与相关操作，属于粗粒度候选，不能据此声称精细操作识别已经验证。
- 薄层板只有一个有效训练窗口，零验证窗口，保留在素材与分类头中，但自动时间线输出禁用该类；高概率也转为 unknown。

## 评测边界

明矾四段沿用同批次分组，两个水螅视频也按同批次保守分组。没有新人员、新批次或新课堂作为独立测试。

训练与验证按完整标注区间划分，优先留出每类最后一个可用区间。三帧时序窗口全部来自同一区间，边界各留一秒，不跨越未知间隙，不使用未来帧。验证仍可能与训练共享同一视频和实验批次，只用于本轮开发与选取 epoch。

`alum-03` 已在历史工作中被查看和评测，本轮仅作为**已知诊断视频**，不称作独立测试，不据其结果反复选参数。单次实验拆成多个文件并不会新增独立实验样本。

2026-10-26 第一轮固定 40 epochs，验证集选中第 6 epoch：

| 数据角色 | 3 帧窗口数 | 原始 top-1 准确率 | 有支持类别宏平均 F1 |
| --- | ---: | ---: | ---: |
| 训练 | 1266 | 100.00% | 1.000 |
| 同批次区间验证 | 452 | 82.96% | 0.660 |
| 已知明矾诊断视频 | 261 | 59.39% | 0.570 |

上述是标注区间内部的分类指标，不是整段视频边界指标、未知拒识指标或课堂自动评分准确率。旧的 33.92% 使用另一组标签、特征和样本口径，不能据本轮数字宣称同口径提升。

## 模型与缓存

冻结已有的 `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` 权重。每秒读取一个有真实解码时间戳的画面，同时计算完整竖屏等比留边视图和中心裁剪视图；拼成每帧 1536 维特征，再用三个已观察帧输入小型时序分类头。仅训练 111565 个头部参数，标准化统计只来自训练窗口。

特征缓存键包含源视频 SHA-256、骨干权重 SHA-256 和采样/变换协议。已存在但损坏的缓存会报错。模型采用 safetensors，标准化数组禁止 pickle；预测前检查协议和骨干、分类头、标准化文件的哈希。

## 运行

在项目根目录使用已经安装 CUDA PyTorch 的 `.venv-vla`。本流程无须把视频上传到外部服务。

训练命令需要指定八段原视频所在的目录与本地预训练权重。为了保留已有实验，指定一个新的输出目录：

```powershell
.\.venv-vla\Scripts\python.exe ml\real_lab_training.py `
  --source-dir "原始八段视频所在目录" `
  --weights output\real-lab-training-20261026\run-v1\backbone.safetensors `
  --output output\real-lab-training-20261026\run-v2
```

对新视频只做预测，不需要动作标注：

```powershell
.\.venv-vla\Scripts\python.exe ml\predict_real_lab.py `
  --video "待分析视频.mp4" `
  --candidate output\real-lab-training-20261026\run-v1 `
  --weights output\real-lab-training-20261026\run-v1\backbone.safetensors `
  --output output\real-lab-training-20261026\new-video-check
```

时间线使用固定、未校准的概率 0.65 和类别差值 0.15 门限；不确定及禁用类别为 unknown，背景不生成动作片段。输出片段的 `score` 一律为空，`requires_review` 一律为 true。不能把这两个门限解释为已验证的置信度。

## 产物

`output/real-lab-training-20261026/run-v1/` 包含：

- `backbone.safetensors`、`head.safetensors`、`normalization.npz`、`head-config.json`：可重载候选模型包。
- `annotations.json`、`annotation-audit.json`、`review-segments.csv`：本轮标注快照、角色和有效窗口数量。
- `report.json`、`evaluation-predictions.csv`：真实训练/验证/诊断指标与逐窗口预测。
- `timelines/<视频ID>/timeline.json` 和 `predictions.csv`：八段原视频的无评分候选时间线。
- `训练评估报告.md`、`validation-class-metrics.png`：方便阅读的结果与补拍重点。

模型与数据按项目惯例位于 Git 忽略目录。迁移时复制整个 run-v1 目录，不要只复制分类头。

## 验证

```powershell
.\.venv-vla\Scripts\python.exe -m pytest ml\test_real_lab_training.py -q
.\.venv-vla\Scripts\python.exe -m ruff check ml\real_lab_training.py ml\predict_real_lab.py ml\test_real_lab_training.py
```

现有测试覆盖非法/重叠标注、批次泄漏声明、整区间留出、因果窗口、缓存损坏、模型校验重载、无标注推理、禁用类别和最小训练产物。合成测试只验证代码逻辑；识别表现以真实视频报告为准。

下一批优先采集不同操作者和独立重复实验。滴管、显微镜、试纸和固体操作需要更多清楚片段，薄层板需要完整点样/展开等操作及独立重复。新增批次应整组留出，保留正确、漏做、错序和无关操作，先确定评测划分再训练。
