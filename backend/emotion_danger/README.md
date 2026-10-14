# 实验教学系统模型包

本压缩包包含当前部署的两类本地模型：

- `emotion/`：可见表情检测
- `danger/`：实验安全检测，包含危险动作、姿态风险和危险物品三个组件

## 情绪模型

- `vit_emotion_seven_int8.onnx`：与 C 盘七类系统相同的 ViT-S/16 INT8 模型，当前后端默认使用
- `vit_emotion_seven.json`：七类标签、输入输出形状和评测元数据
- `emotion-model.json`：旧版五类备用分类器，保留作历史兼容，不参与当前默认推理
- `metrics-summary.json`：旧版模型评测文件；七类模型的指标见 `vit_emotion_seven.json`

七类输出顺序固定为：`anger`、`disgust`、`fear`、`happiness`、`neutral`、`sadness`、`surprise`。
输入使用 YuNet 扩展方形人脸裁剪，转灰度后重复为三通道，再进行 ImageNet 归一化。结果表示可见面部表情模式，不代表真实心理状态或医学诊断。

## 危险检测模型

### 危险动作

`danger/behavior/` 使用 MediaPipe Pose 人体关键点生成时序特征，识别：

- 疑似打架或冲突
- 疑似推搡
- 疑似摔倒
- 疑似快速奔跑

当前危险行为告警阈值为 `0.75`。验证数据为合成运动特征，不能作为真实实验室准确率。

### 姿态风险

`danger/posture/` 识别持续低头、身体前倾、躯干偏斜等姿态风险。

### 危险物品

`danger/objects/` 使用 YOLO11n ONNX，重点检测：

- 防护实验室手套
- 个人水杯、饮料瓶

当前配置中的检测阈值为手套 `0.70`、水杯或饮料瓶 `0.80`。

## 在当前项目中使用

将对应目录复制到项目的 `public/models/` 下，并保持以下目录名：

```text
public/models/lab-emotion/
public/models/lab-behavior/
public/models/lab-posture/
public/models/lab-safety-yolo/
```

本模型包只包含模型和评测文件，不包含 MediaPipe Pose、Face、Hand 模型及 ONNX Runtime。接收方如果要运行完整系统，还需要对应的前端推理代码和这些运行时依赖。

所有模型均设计为浏览器本地推理，视频不需要上传服务器。
