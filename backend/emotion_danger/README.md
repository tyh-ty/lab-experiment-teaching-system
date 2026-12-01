# 后端情绪与安全模型

当前运行入口为 backend/emotion_safety.py，由 backend_api.py 调用，在本机 Python 服务内推理。视频先上传到本机 Next.js 服务；本目录不是浏览器端模型安装说明。

## 实际加载位置

路径相对于 backend/emotion_danger/：

- emotion/face_detection_yunet_2023mar.onnx：人脸检测。
- emotion/vit_emotion_seven_int8.onnx：七类表情候选概率。
- danger/objects/detector.onnx：手套和饮料等物品检测。
- danger/posture/posture-model.json：姿态风险 MLP。
- danger/behavior/behavior-model.json：时序危险行为 MLP。

面部动作细化另需 backend/models/face_landmarker.task。运行依赖包括 OpenCV、MediaPipe、NumPy、ONNX Runtime，见根目录 requirements.txt。

情绪结果使用 anger/disgust/fear/happiness/neutral/sadness/surprise，并可输出 uncertain。实际结果会结合面部动作及短时历史细化，不应使用旧五类说明或旧模型验证数字描述当前整体效果。可见表情候选不代表心理状态诊断。

物品、姿态和危险行为阈值以 emotion_safety.py 及加载的模型 JSON 为准。旧模型包的合成数据指标不能当作真实实验室准确率。完整评分流程及启动步骤见根目录 使用说明.md。
