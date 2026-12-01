# 2026-10-31 动作模型训练与准确率对照

范围纠正：用户随后明确目标是单摆、酸碱滴定等原有教学实验。本文件是此前误选生化实验模型的研究记录，不代表目标模型的改进或本任务完成。正确范围的后续结果与复现命令见 `ml/TEACHING_ACTION_ACCURACY_20261031.md`。

本轮完成了基线复现和两组候选训练。**开发验证从 84.27% 提升到 89.12%，但已知诊断视频从 57.36% 降到 53.58%，尚未获得适合替换线上模型的泛化提升。** 服务默认模型保持原状；候选供后续研究，不建议直接部署。

## 评测对象与代码位置

- 本轮对象是生化实验共用的 13 类动作/画面候选，当前默认包为 `output/action-context-20261027-v1/candidate`，调用位置为 `backend/experiment_inference.py`。
- 特征为冻结 ViT 的全局画面和局部器材视图、原骨架编码，共 3328 维，输入 `[1,6,3328]`；最长约 3.2 秒的因果画面上下文。
- 原时序头定义为 `ml/vla_probe_model.py:TemporalHead`；历史数据构建、区间划分及骨架输入来自 `ml/real_lab_training.py`、`ml/continue_real_action_model.py` 和 `output/action-rgb-fusion-20261027-v1/experiment.py`。
- 新训练与导出入口：`ml/improve_context_action_model.py`。数据缓存经过原审计和 SHA-256 校验，复用原划分及跨角色图像交集检查，新增规范化仅使用训练数据。
- 单摆的六类模型由另一条 `ActionRecognizer` 路径处理；本轮没有更换它。表情和安全模型也未改动。

## 固定口径结果

训练 2646 个窗口，开发验证 928 个窗口，已知诊断 `alum-03` 530 个窗口。窗口重叠且存在同批次来源，不能将这些数量解释为独立视频数。

| 模型 | 开发验证 top-1 | 开发验证有支持类宏 F1 | 已知诊断 top-1 |
| --- | ---: | ---: | ---: |
| 原默认模型，重新加载并复现 | 782/928 = 84.2672% | 0.6904 | 304/530 = 57.3585% |
| v3 来源/类别加权 + mixup + 平滑，epoch 11 | 823/928 = 88.6853% | 0.7284 | 275/530 = 51.8868% |
| v4 全局+局部 RGB 正则化线性头 | 827/928 = 89.1164% | 0.7375 | 284/530 = 53.5849% |

v4 相对基线开发验证增加 **4.8491 个百分点、45 个正确窗口**；诊断减少 **3.7736 个百分点、20 个正确窗口**。三者训练集 top-1 都是 100%，这与诊断差距共同说明现有样本上的拟合不能代表跨视频可靠性。

## 实际尝试与原因

1. **v4 正则化线性头**：对全局 RGB、全局+局部 RGB、全部模态分别提取均值、最后观测及首尾差；训练均值/标准差规范化后进行样本 L2 归一化，拟合带截距的 ridge 头。限制分类头复杂度，比较骨架在近景/遮挡素材上是否有贡献。三组通道各训练五个正则化系数，并对纯新头及三个与旧模型的概率混合比例做开发验证，共 60 组候选。最终选择全局+局部 RGB、alpha=0.01、纯新头；分数倍率 8 仅用开发验证 NLL 选取，没有独立置信度校准证据。
2. **v3 神经网络正则化**：固定随机种子，比较平滑、mixup、来源/类别加权 mixup、冻结投影的 mixup 四组，各 40 epochs。AdamW、余弦学习率、weight decay=0.05、label smoothing=0.05，训练特征加入小噪声。来源/类别加权用于降低长视频和高频来源的主导效应。验证选中的方案学习率 1e-4、mixup alpha=0.4，第 11 epoch；冻结投影方案选中第 27 epoch，开发验证 87.2845%。单独平滑和普通 mixup 都未超过原模型，保留 epoch 0 控制。
3. 两类训练函数都只接收训练与开发验证角色。诊断在候选选择写入 `selection.json` 后评估，不参与参数或 checkpoint 排名。由于它早已被查看，本报告始终将它称为“已知诊断”，没有新增独立测试。

所有试验对照在 `output/action-improve-20261031-v4/experiment-comparison.csv`；完整逐类指标、混淆矩阵、每个 epoch 历史、逐窗口预测保存在各 run 的 JSON/CSV。

## unknown 与覆盖率检查

保持现有置信度 0.65、类别差值 0.15 及禁用薄层板类别的策略，未通过降低门限制造提升。

| 模型 | 开发验证接收覆盖率 | 开发验证接收样本准确率 | 诊断接收覆盖率 | 诊断接收样本准确率 |
| --- | ---: | ---: | ---: | ---: |
| 原模型 | 89.66% | 87.38% | 66.98% | 65.35% |
| v4 | 83.30% | 95.08% | 19.81% | 80.95% |
| v3 | 70.15% | 92.78% | 17.55% | 56.99% |

v4 在诊断上更频繁拒识；95.08% 是开发验证已接收子集的准确率，不能替代 89.12% 全窗口准确率。诊断中被正确接收的窗口从 232/530 降至 85/530，进一步支持暂不部署。详见 `output/action-improve-20261031-v4/acceptance-audit.json`。

## 复现命令

在 PowerShell 执行以下绝对路径命令；每次使用新的输出目录，脚本会拒绝覆盖旧 run。无需下载新权重或上传视频。依赖本项目中既有审计缓存、历史候选和 `.venv-vla`，迁移时必须一并保留。

```powershell
Set-Location -LiteralPath 'D:\project_20260718_102644'
& 'D:\project_20260718_102644\.venv-vla\Scripts\python.exe' -u 'D:\project_20260718_102644\ml\improve_context_action_model.py' --method ridge --output 'D:\project_20260718_102644\output\action-improve-20261031-reproduce-ridge'
& 'D:\project_20260718_102644\.venv-vla\Scripts\python.exe' -u 'D:\project_20260718_102644\ml\improve_context_action_model.py' --method regularized --output 'D:\project_20260718_102644\output\action-improve-20261031-reproduce-regularized'
& 'D:\project_20260718_102644\.venv-vla\Scripts\python.exe' -m pytest 'D:\project_20260718_102644\ml\test_improve_context_action_model.py' 'D:\project_20260718_102644\ml\test_predict_experiment_video.py' 'D:\project_20260718_102644\ml\test_finetune_real_action_model.py' 'D:\project_20260718_102644\ml\test_continue_real_action_model.py' -q
```

本机 PyTorch `2.11.0+cu128`，NVIDIA GeForce RTX 5060 Laptop GPU，随机种子 20261031。基线会在每次运行中重新加载校验并评测。run 启动时保存 `training-source.py` 源码快照与摘要；`fixed-features.npz` 保存固定输入与标签，report 记录其 SHA-256。源码快照是追溯材料，复现使用上述项目中原位置的脚本。

## 验证、产物与未解决事项

- 39 项相关测试通过，新增测试防止不同 ridge 试验共享并修改统计张量，并验证原始特征输入的 ONNX 等价性；Ruff 通过。
- v4 导出与 Torch 在 32 个真实验证窗口上最大绝对误差 `2.19345e-05`；v3 为 `1.43051e-06`。v4 包的六帧图片+骨架样例实际运行成功。它只证明可加载和接口兼容，不是新增准确率证据。
- 候选包分别在 `output/action-improve-20261031-v3/candidate`、`output/action-improve-20261031-v4/candidate`，均保留原输入协议和禁用类别策略。模型头 state 格式以新训练脚本为准，ONNX 内已嵌入所需规范化。
- 初始 v1 发现统计张量共享问题，v2 的各 alpha 间倍率未重置，均已标记 superseded 并保留原日志。两个问题经审查修复后完整重跑 v4；v1/v2 不作为最终改进证据。
- 候选配置旧 `selected_epoch` 展示字段已修正：v3 为 11，ridge 移除 epoch 字段；该元数据修正不改变权重和预测。
- 没有修改服务默认配置、现有权重、原始数据或既有标注；没有提交 Git 或部署候选。

当前缺少不同操作者、独立重复实验的目标类标注。薄层板没有验证支持，滴管等类支持很少，现有标签也不表达操作正确性与教师评分。下一步应采集并标注这些独立批次，按完整来源留出后训练与验收；本轮结果不足以声称模型已经可用于可靠课堂自动评分。
