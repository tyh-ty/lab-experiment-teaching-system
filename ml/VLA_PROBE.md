# 冻结 SmolVLA 主干与实验动作分类头

本实验验证老师提出的“冻结预训练主体，只训练末端分类层”。使用真实 `lerobot/smolvla_base` 检查点的视觉语言分支，对单摆六类语义动作训练一个小型时序分类头。它是独立候选实验，不修改系统中的正式模型或启用自动成绩。

2026-10-19 首轮实测：冻结 302,856,384 个主干参数，训练 270,918 个头部参数。13 个原视频来源的 452 个训练片段、2 个来源的 22 个验证片段、6 个来源的 161 个测试片段；固定 60 epochs，最佳验证 epoch 为 36。相同测试片段旧模型 accuracy=25.47%、macro-F1=0.1779，新头 accuracy=49.07%、macro-F1=0.3764。新头释放动作 recall=0/10，记录 recall=1/8；仍不适合可靠自动评分。训练 accuracy=100%，验证 accuracy=54.55%，存在明显泛化限制。

上述是修正“两种输入均留在同一动作区间”后的最终结果。早期边界修正前的 51.55% 只属于中间运行，不用作最终结论。整段 114 秒测试视频另运行得到 564 个时间点预测、28 个动作候选片段；这只证明连续推理链路可运行。

## 模型范围

- 冻结视觉编码器、视觉连接器和 16 层语言 Transformer，严格加载全部匹配参数；缺失或形状不符直接失败。
- 固定中性实验描述，不输入片段真值、正确步骤顺序、视频进度或下一步名称。
- 每帧输出 1920 维特征，三个因果采样帧组成分类输入。新头包含特征投影、时间均值/末帧/首尾差分与分类层。
- 只训练新头；标准化统计仅从训练集计算，最优 epoch 仅用验证集选择。
- 模型与基础配置固定 Hugging Face commit，图像内容和特征协议共同决定缓存键。
- 这是分类特征协议：使用 Transformers 的双向前缀计算，不声称与 LeRobot 的机器人策略前向数值一致。没有机器人状态、动作专家或控制输出。

SmolVLA 检查点配置为 `train_expert_only=true`。本实验没有使用动作专家，结果应解释为“冻结 SmolVLA 视觉语言分支的特征探针”，不能把分类收益归因于机器人动作训练，也不能据此声称 VLA 胜过普通 VLM。

## 环境

本机已创建 `.venv-vla`，通过 `--system-site-packages` 使用项目 `.conda-yolo` 的 CUDA PyTorch，新增依赖仅安装在该虚拟环境中。

```powershell
Set-Location D:\project_20260718_102644
.\.conda-yolo\python.exe -m venv --system-site-packages .venv-vla
.\.venv-vla\Scripts\python.exe -m pip install -r ml\requirements-vla-probe.txt
```

已验证 Windows / Python 3.11、RTX 5060 Laptop 8 GB、PyTorch 2.11.0+cu128、Transformers 4.53.3。全新环境还需单独安装适配硬件的 PyTorch；测试工具 pytest、pytest-cov、ruff 不属于运行依赖。

首次运行下载约 907 MB 的 SmolVLA 权重及 tokenizer/config；后续可使用 `--offline`。下载缓存位于 `ml/cache/huggingface`，逐帧特征位于 `ml/cache/vla-probe/frames`。

## 训练与相同片段对照

```powershell
.\.venv-vla\Scripts\python.exe ml\run_vla_probe.py prepare
.\.venv-vla\Scripts\python.exe ml\run_vla_probe.py extract --offline --batch-size 6
.\.venv-vla\Scripts\python.exe ml\run_vla_probe.py train --epochs 60
.\.venv-vla\Scripts\python.exe ml\compare_vla_probe_baseline.py
```

首次在新机器运行时去掉 `--offline`。CLI 默认从脚本位置定位项目根目录，也支持 `--root`。

清单继承已冻结的训练/验证来源与 `model1=independent-test` 测试来源，同一原始视频的重剪辑必须在同一集合；不把 `seen-source-test` 当独立测试。标注 SHA-256 发生变化时停止。当前原标注仍包含初步或历史复核质量限制。

分类片段只从已标注动作内部取样，保留基线所需的完整 12 帧历史；未知、转场和边界混合片段未进入这项分类评测。RGB 每段三帧与旧模型 10 FPS 骨架窗口的采样密度不同，对照固定的是片段真值和结束时间。

`output/vla-probe/run/` 保存：

- `head.safetensors`、`normalization.npz`、`head-config.json`：分类头及特征协议。
- `report.json`：训练、验证、测试指标与逐类支持数。
- `predictions.csv`：每个片段的真值、预测与未校准置信度。
- `baseline-comparison.json`：安装权重哈希核对后，两个模型在完全相同测试片段上的对照。

测试指标只在验证集选定分类头之后计算。验证来源只有两个、部分动作样本很少；后续需要新增独立验证与课堂盲测数据，不应在这些测试结果上反复选参数。

## 整段视频候选步骤

```powershell
.\.venv-vla\Scripts\python.exe ml\predict_vla_probe.py `
  --video datasets\simple-pendulum\BV16Q7wzTEHB-independent\pendulum_pose_input_10fps.mp4 `
  --head-dir output\vla-probe\run `
  --output output\vla-probe\timeline-BV16Q7wzTEHB --offline --batch-size 6
```

该入口不读取动作标注，按时间连续抽帧、分类并调用已有片段/步骤聚合逻辑。输出 `timeline.json` 和 `predictions.csv`，分数字段保持空值，仅供人工核查。未知拒识目前依赖未校准 softmax 阈值及类别差值，没有训练独立未知类别。

整段预测能运行不等于步骤识别通过验收。需要另评估片段边界、漏检、错误步骤与遮挡；本轮纯片段分类结果不能替代这些指标。当前实现也不跟踪操作者身份，多人视频不能保证动作归属。

## 测试

```powershell
.\.venv-vla\Scripts\python.exe -m pytest ml\test_vla_probe.py ml\test_vla_probe_runner.py ml\test_compare_vla_probe_baseline.py ml\test_predict_vla_probe.py -q
```

测试覆盖来源隔离、标注完整性、时间边界、权重严格加载、冻结状态、缓存失效、训练集标准化、验证集选优、相同片段对照、连续时间采样与不输出成绩。随机特征或合成视频测试只验证代码契约，真实识别效果只看真实视频报告。

参考：[SmolVLA 论文](https://arxiv.org/abs/2506.01844)、[官方模型](https://huggingface.co/lerobot/smolvla_base)、[LeRobot](https://github.com/huggingface/lerobot)。
