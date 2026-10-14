# YOLO11n 五类器材检测训练

训练入口是 `ml/train_yolo11n_detector.py`。脚本固定随机种子为 42，启用 Ultralytics deterministic 模式，关闭 TF32、cuDNN benchmark 和 AMP；Windows 默认 `workers=0`，减少数据加载进程带来的不稳定性。

数据集必须按以下顺序定义五类：

1. `pendulum stand`
2. `pendulum bob`
3. `meter ruler`
4. `vernier caliper`
5. `stopwatch`

脚本会先审计图片、YOLO 标签、类别编号、边界框范围、缺失标签和类别覆盖，再开始训练。

## 标准模式：保留独立验证集

标准模式保持原有行为：只使用 YAML 的 `train` 训练，使用 `val` 验证，训练后再次验证并导出验证指标最好的 `best.pt`。

```powershell
$yoloPython = 'D:\project_20260718_102644\.conda-yolo\python.exe'
& $yoloPython .\ml\train_yolo11n_detector.py `
  --data .\ml\data\lab_equipment_yolo_reviewed\data.yaml `
  --model .\.conda-yolo\weights\yolo11n.pt `
  --epochs 100 `
  --imgsz 640 `
  --batch 8 `
  --device 0 `
  --workers 0 `
  --project .\ml\runs\detect `
  --name lab-equipment-yolo11n `
  --output .\ml\output\lab-yolo
```

如果审核中的验证集暂时没有覆盖全部五类，可显式添加 `--allow-missing-val-classes`。这只允许继续做阶段性评估，不会让缺失类别的指标变得可信。

## 生产全量模式：114 张全部参与训练

当独立验证结果已经记录、目标是生成一个使用全部已审核数据的部署候选模型时，使用生产全量模式：

```powershell
& $yoloPython .\ml\train_yolo11n_detector.py `
  --data .\ml\data\lab_equipment_yolo_reviewed\data-production-all.yaml `
  --model .\.conda-yolo\weights\yolo11n.pt `
  --epochs 200 `
  --imgsz 640 `
  --batch 8 `
  --device 0 `
  --workers 0 `
  --project .\ml\runs\detect `
  --name lab-equipment-yolo11n-production-all `
  --output .\ml\output\lab-yolo-production-all `
  --production-all-data `
  --allow-train-val-overlap
```

这个模式会读取 YAML 的 `train` 和 `val`，按规范化后的绝对路径去重，生成全量图片清单并传给 Ultralytics。当前审核数据应合并为 114 张唯一图片。它还会：

- 强制 `val=False`，并跳过脚本额外执行的 `model.val()`。
- 设置 `patience=0`，固定跑满显式传入的 `--epochs`。
- 从训练结果选择并部署 `last.pt`，不会选择 `best.pt`。
- 禁止与 `--resume`、`--smoke` 组合。
- 要求显式传入 `--allow-train-val-overlap`，确认已知晓没有独立验证集。

注意：Ultralytics 可能在最后一个 epoch 内部对同一批全量数据执行一次最终评估。它不是独立验证，不能作为泛化精度。`metrics-summary.json` 会明确记录：

```json
{
  "independentEvaluation": false,
  "checkpointPolicy": "last",
  "allDataTraining": true
}
```

## 一轮冒烟测试

冒烟测试仅适用于标准模式，会固定训练 1 个 epoch，但仍执行验证、ONNX 导出和产物检查：

```powershell
& $yoloPython .\ml\train_yolo11n_detector.py `
  --data .\ml\data\lab_equipment_yolo_reviewed\data.yaml `
  --model .\.conda-yolo\weights\yolo11n.pt `
  --device 0 `
  --workers 0 `
  --project .\ml\runs\detect `
  --name lab-equipment-yolo11n-smoke `
  --output .\ml\output\lab-yolo-smoke `
  --smoke
```

## 断点续训

断点续训仅适用于标准模式。不传路径时，`--resume` 使用 `PROJECT/NAME/weights/last.pt`：

```powershell
& $yoloPython .\ml\train_yolo11n_detector.py `
  --data .\ml\data\lab_equipment_yolo_reviewed\data.yaml `
  --epochs 100 `
  --project .\ml\runs\detect `
  --name lab-equipment-yolo11n `
  --output .\ml\output\lab-yolo `
  --resume
```

也可以显式传入 checkpoint：

```powershell
--resume .\ml\runs\detect\lab-equipment-yolo11n\weights\last.pt
```

## 部署产物

标准模式的 `--output` 目录包含 `best.pt`；生产全量模式包含 `last.pt`。两种模式都会生成：

- `detector.onnx`：FP32、固定 `1x3x640x640` 输入、opset 17、`dynamic=False`、`simplify=True`、无内嵌 NMS。
- `metrics-summary.json`：参数、数据审计、checkpoint 来源、训练/验证状态、版本和 SHA-256。
- `detector-config.json`：与浏览器 object-detector Worker 一致的五类配置。

脚本会在复制部署产物前运行 ONNX checker，并再次确认输入是静态 FP32 `1x3x640x640`。实时摄像头和上传视频应加载同一份 `detector.onnx` 与 `detector-config.json`，避免两条识别链路使用不同模型。

生产全量模型只是部署候选，不等于精度已经被证明。真正判断提升仍需要后续新增、未参与这次训练的图片或视频作为独立测试集。
