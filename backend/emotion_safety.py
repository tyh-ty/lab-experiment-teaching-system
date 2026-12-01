"""
情感识别 + 实验室安全检测模块
- 情感: 七类 ViT-S/16 ONNX (vit_emotion_seven_protected_blend.onnx 优先，回退 vit_emotion_seven_int8.onnx；7类logits → 7类中文标签 + uncertain) + YuNet 人脸检测 (face_detection_yunet_2023mar.onnx)
- 安全物品: YOLO11n ONNX (detector.onnx，防护手套/水杯饮料瓶)
- 危险动作: 时序MLP (behavior-model.json) 或 ST-GCN++ ONNX (stgcnpp-behavior.onnx，由 LAB_BEHAVIOR_MODEL=mlp|stgcnpp 切换；12帧窗口 → 打架/推搡/摔倒/奔跑)
- 姿态风险: MLP (posture-model.json，69维姿态特征 → 直立/操作弯腰/姿态风险)

输入: 视频帧 + 骨架关键点序列 (MediaPipe / RTMW)
输出: emotionAnalysis + safetyAnalysis 两个结果块
"""

import json
import logging
import os
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_BASE = Path(__file__).parent / "emotion_danger"
FACE_LANDMARKER_PATH = Path(__file__).parent / "models" / "face_landmarker.task"

EMOTION_KEYS = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
EMOTION_LABELS = {
    "anger": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happiness": "开心",
    "neutral": "中性",
    "sadness": "悲伤",
    "surprise": "惊讶",
    "uncertain": "表情不确定",
}


def _normalise_probabilities(probabilities):
    values = {
        key: max(0.0, float(probabilities.get(key, 0.0)))
        for key in EMOTION_KEYS
    }
    total = sum(values.values())
    if total <= 1e-8:
        return {key: 1.0 / len(EMOTION_KEYS) for key in EMOTION_KEYS}
    return {key: value / total for key, value in values.items()}


def _mean_score(scores, *names):
    values = [float(scores.get(name, 0.0)) for name in names]
    return sum(values) / len(values) if values else 0.0


def refine_emotion_prediction(
    probabilities,
    blendshapes=None,
    previous_probabilities=None,
    time_delta=None,
):
    """Fuse ViT probabilities with observable facial actions and short-term history.

    The face-action rule is deliberately narrow: only a bilateral mouth smile can
    override a negative ViT prediction. Ambiguous outputs are rejected instead of
    being presented as a confident psychological conclusion.
    """
    probs = _normalise_probabilities(probabilities)
    scores = blendshapes or {}

    smile_left = float(scores.get("mouthSmileLeft", 0.0))
    smile_right = float(scores.get("mouthSmileRight", 0.0))
    smile = (smile_left + smile_right) / 2.0
    bilateral_smile = min(smile_left, smile_right)
    cheek = _mean_score(scores, "cheekSquintLeft", "cheekSquintRight")
    frown = _mean_score(scores, "mouthFrownLeft", "mouthFrownRight")
    mouth_shrug = float(scores.get("mouthShrugLower", 0.0))
    brow_inner_up = float(scores.get("browInnerUp", 0.0))
    happy_evidence = 0.70 * smile + 0.20 * bilateral_smile + 0.10 * cheek
    negative_evidence = 0.60 * frown + 0.25 * mouth_shrug + 0.15 * brow_inner_up

    stable_smile = (
        smile >= 0.22
        and bilateral_smile >= 0.15
        and happy_evidence >= negative_evidence + 0.12
    )
    if stable_smile:
        smile_certainty = float(np.clip((happy_evidence - 0.18) / 0.35, 0.0, 1.0))
        target_happy = max(probs["happiness"], 0.55 + 0.30 * smile_certainty)
        other_total = max(1e-8, 1.0 - probs["happiness"])
        remaining = max(0.0, 1.0 - target_happy)
        for key in EMOTION_KEYS:
            if key != "happiness":
                probs[key] = probs[key] / other_total * remaining
        probs["happiness"] = target_happy

    temporal_weight = 0.0
    if previous_probabilities and time_delta is not None and 0.0 <= time_delta <= 2.5:
        temporal_weight = 0.36 * (1.0 - time_delta / 3.0)
        if stable_smile:
            temporal_weight *= 0.45
        previous = _normalise_probabilities(previous_probabilities)
        probs = {
            key: probs[key] * (1.0 - temporal_weight) + previous[key] * temporal_weight
            for key in EMOTION_KEYS
        }
        probs = _normalise_probabilities(probs)

    ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    top_kind, top_probability = ranked[0]
    margin = top_probability - ranked[1][1]
    if top_probability < 0.45 or margin < 0.10:
        kind = "uncertain"
    else:
        kind = top_kind

    rounded = {key: round(value, 3) for key, value in probs.items()}
    signals = {
        "smile": round(smile, 3),
        "bilateralSmile": round(bilateral_smile, 3),
        "happyEvidence": round(happy_evidence, 3),
        "negativeEvidence": round(negative_evidence, 3),
        "stableSmile": stable_smile,
        "margin": round(margin, 3),
        "temporalWeight": round(temporal_weight, 3),
    }
    return kind, EMOTION_LABELS[kind], round(top_probability, 3), rounded, signals

# ============================================================
# JSON MLP 加载与推理
# ============================================================
class JsonMLP:
    def __init__(self, json_path):
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.feature_names = data["featureNames"]
        self.classes = data["classes"]  # [{kind, label, summary, ...}]
        self.normalization = data["normalization"]  # {mean, scale}
        self.layers = data["classifier"]["layers"]
        self.min_confidence = data.get("minimumConfidence", 0.5)
        self.risk_confidence = data.get("riskConfidence", 0.75)

    def predict(self, features):
        """features: np.array [N] 原始特征 → (class_kind, confidence, label, summary)"""
        x = np.array(features, dtype=np.float32)
        # 归一化
        mean = np.array(self.normalization["mean"], dtype=np.float32)
        scale = np.array(self.normalization["scale"], dtype=np.float32)
        x = (x - mean) / np.maximum(scale, 1e-6)
        # MLP 前向
        for layer in self.layers:
            w = np.array(layer["weights"], dtype=np.float32)
            b = np.array(layer["bias"], dtype=np.float32)
            x = x @ w.T + b
            if layer["activation"] == "relu":
                x = np.maximum(x, 0)
            elif layer["activation"] == "sigmoid":
                x = 1 / (1 + np.exp(-x))
        # softmax
        e = np.exp(x - np.max(x))
        probs = e / e.sum()
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        cls = self.classes[idx]
        return cls["kind"], conf, cls.get("label", cls["kind"]), cls.get("summary", "")


# ============================================================
# ONNX 模型
# ============================================================
class YuNetFaceDetector:
    """YuNet 人脸检测 ONNX: 固定输入 [1,3,640,640]，多尺度输出（部署端一致）"""

    INPUT_SIZE = 640
    STRIDES = [8, 16, 32]

    def __init__(self):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(
            str(MODEL_BASE / "emotion" / "face_detection_yunet_2023mar.onnx"),
            providers=["CPUExecutionProvider"])

    def detect(self, frame_bgr, score_thresh=0.6, nms_thresh=0.3):
        """返回最大人脸框 [x, y, w, h]（像素），未检测到返回 None"""
        import cv2
        h, w = frame_bgr.shape[:2]
        img = cv2.resize(frame_bgr, (self.INPUT_SIZE, self.INPUT_SIZE))
        x = img.astype(np.float32)  # BGR float32，无归一化
        x = x.transpose(2, 0, 1)[None]  # [1,3,640,640]
        outputs = self.sess.run(None, {self.sess.get_inputs()[0].name: x})
        out_names = [o.name for o in self.sess.get_outputs()]
        out_dict = dict(zip(out_names, outputs))

        detections = []
        for s in self.STRIDES:
            cls_pred = out_dict[f"cls_{s}"][0].reshape(-1)
            obj_pred = out_dict[f"obj_{s}"][0].reshape(-1)
            bbox_pred = out_dict[f"bbox_{s}"][0].reshape(-1, 4)

            grid = self.INPUT_SIZE // s
            # 每格 1 个 anchor（2023mar 输出 N = grid*grid）
            cx = np.tile(np.arange(grid) * s + s / 2, grid).astype(np.float32)
            cy = np.repeat(np.arange(grid) * s + s / 2, grid).astype(np.float32)
            centers = np.stack([cx, cy], axis=-1)          # [grid*grid, 2]

            score = cls_pred * obj_pred
            bbox_px = bbox_pred * s  # (l, t, r, b) 像素偏移
            x1 = centers[:, 0] - bbox_px[:, 0]
            y1 = centers[:, 1] - bbox_px[:, 1]
            x2 = centers[:, 0] + bbox_px[:, 2]
            y2 = centers[:, 1] + bbox_px[:, 3]

            keep = score >= score_thresh
            for i in np.where(keep)[0]:
                detections.append([x1[i], y1[i], x2[i], y2[i], score[i]])

        if not detections:
            return None
        dets = np.array(detections, dtype=np.float32)

        # NMS
        order = np.argsort(-dets[:, 4])
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            if len(order) == 1:
                break
            # IoU
            xx1 = np.maximum(dets[i, 0], dets[order[1:], 0])
            yy1 = np.maximum(dets[i, 1], dets[order[1:], 1])
            xx2 = np.minimum(dets[i, 2], dets[order[1:], 2])
            yy2 = np.minimum(dets[i, 3], dets[order[1:], 3])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            area_i = max((dets[i, 2] - dets[i, 0]) * (dets[i, 3] - dets[i, 1]), 1e-6)
            area_o = np.maximum((dets[order[1:], 2] - dets[order[1:], 0]) *
                                (dets[order[1:], 3] - dets[order[1:], 1]), 1e-6)
            iou = inter / (area_i + area_o - inter + 1e-6)
            order = order[1:][iou < nms_thresh]

        if not keep:
            return None
        best = dets[keep[0]]
        # 映射回原图
        sx = w / self.INPUT_SIZE
        sy = h / self.INPUT_SIZE
        return [float(best[0] * sx), float(best[1] * sy),
                float((best[2] - best[0]) * sx), float((best[3] - best[1]) * sy)]


class EmotionViT:
    """七类 ViT-S/16 情感模型: 输入 [1,3,224,224] → 7 logits
    类别顺序: anger, disgust, fear, happiness, neutral, sadness, surprise
    预处理与部署端一致: 灰度 → 三通道复制 → ImageNet 归一化
    """
    CLASSES = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]

    def __init__(self, model_path=None, resize_interpolation=None):
        import onnxruntime as ort
        import os
        if model_path is None:
            cand_path = MODEL_BASE / "emotion" / "vit_emotion_seven_protected_blend.onnx"
            prod_path = MODEL_BASE / "emotion" / "vit_emotion_seven_int8.onnx"
            default_path = cand_path if cand_path.exists() else prod_path
            model_path = os.getenv("EMOTION_MODEL_PATH", str(default_path))
        self.model_path = str(model_path)
        self.resize_interpolation = resize_interpolation or os.getenv("EMOTION_RESIZE_INTERPOLATION", "auto")
        self.sess = ort.InferenceSession(
            self.model_path,
            providers=["CPUExecutionProvider"])
        self.face_detector = None
        try:
            self.face_detector = YuNetFaceDetector()
        except Exception as e:
            print(f"  YuNet face detector unavailable: {e}")

    def detect_face(self, frame_bgr, pose_landmarks=None):
        """YuNet 检测人脸并扩展 1.45 倍方形区域；回退到 Pose 关键点裁剪"""
        import cv2
        h, w = frame_bgr.shape[:2]
        if self.face_detector is not None:
            box = self.face_detector.detect(frame_bgr)
            if box is not None:
                x, y, bw, bh = box
                # 1.45 倍方形扩展（与部署端一致）
                cx, cy = x + bw / 2, y + bh / 2
                side = max(bw, bh) * 1.45
                x1 = int(cx - side / 2)
                y1 = int(cy - side / 2)
                x2 = int(cx + side / 2)
                y2 = int(cy + side / 2)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 >= 30 and y2 - y1 >= 30:
                    return frame_bgr[y1:y2, x1:x2]
        # 回退：Pose 关键点裁剪
        if pose_landmarks is not None:
            return get_face_crop(frame_bgr, pose_landmarks)
        return None

    def predict(self, face_bgr):
        """face_bgr: 方形人脸 BGR → (kind, label, confidence, probabilities)"""
        import cv2
        h, w = face_bgr.shape[:2]
        if self.resize_interpolation == "area":
            interp = cv2.INTER_AREA
        elif self.resize_interpolation == "linear":
            interp = cv2.INTER_LINEAR
        else:  # "auto": 匹配评测/训练口径，小图(<224)用LINEAR上采样，大图(>=224)用AREA下采样
            interp = cv2.INTER_AREA if min(h, w) >= 224 else cv2.INTER_LINEAR

        img = cv2.resize(face_bgr, (224, 224), interpolation=interp)
        # 部署端一致预处理: 灰度 → 三通道复制 → 归一化
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / \
            np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32)  # [1,3,224,224]
        logits = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
        probs = np.exp(logits - np.max(logits))
        probs = probs / probs.sum()
        idx = int(np.argmax(probs))
        kind = self.CLASSES[idx]
        label = EMOTION_LABELS[kind]
        probabilities = {c: round(float(probs[i]), 3) for i, c in enumerate(self.CLASSES)}
        return kind, label, float(probs[idx]), probabilities


class SafetyYOLO:
    """YOLO11n ONNX: 检测防护手套(0)/水杯饮料瓶(1)"""
    CLASSES = {0: "protective laboratory gloves", 1: "personal drinking cup, mug, or beverage bottle"}
    THRESHOLDS = {0: 0.70, 1: 0.80}
    CLASS_LABELS = {0: "防护手套", 1: "水杯/饮料瓶"}

    def __init__(self):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(
            str(MODEL_BASE / "danger" / "objects" / "detector.onnx"),
            providers=["CPUExecutionProvider"])

    @staticmethod
    def _nms_class(boxes, scores, nms_thresh):
        """Standard greedy IoU-NMS for a single class."""
        if len(scores) == 0:
            return []
        order = np.argsort(-scores)
        keep = []
        while len(order) > 0:
            i = int(order[0])
            keep.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_i = max((boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]), 1e-6)
            area_r = np.maximum((boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]), 1e-6)
            iou = inter / (area_i + area_r - inter + 1e-6)
            order = rest[iou < nms_thresh]
        return keep

    def detect(self, frame_bgr, nms_thresh=0.45):
        """返回 [{class, label, confidence, bbox}]（按类别做标准 IoU-NMS 去重）"""
        import cv2
        h, w = frame_bgr.shape[:2]
        # letterbox 到 640
        scale = 640 / max(h, w)
        nw, nh = int(w * scale), int(h * scale)
        img = cv2.resize(frame_bgr, (nw, nh))
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = img
        x = canvas[:, :, ::-1].astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        out = self.sess.run(None, {"images": x})[0][0]  # [6, 8400]

        cls_scores = out[4:, :]  # [num_classes, N]
        cls_ids = np.argmax(cls_scores, axis=0)
        confs = cls_scores[cls_ids, np.arange(cls_scores.shape[1])]

        detections = []
        for cls_id in sorted(self.CLASSES.keys()):
            threshold = self.THRESHOLDS.get(cls_id, 0.5)
            mask = (cls_ids == cls_id) & (confs >= threshold)
            if not np.any(mask):
                continue
            cx = out[0, mask]
            cy = out[1, mask]
            bw = out[2, mask]
            bh = out[3, mask]
            boxes = np.stack([
                (cx - bw / 2.0) / scale,
                (cy - bh / 2.0) / scale,
                (cx + bw / 2.0) / scale,
                (cy + bh / 2.0) / scale,
            ], axis=1).astype(np.float32)
            scores = confs[mask].astype(np.float32)
            for idx in self._nms_class(boxes, scores, nms_thresh):
                x1, y1, x2, y2 = boxes[idx]
                detections.append({
                    "class": self.CLASSES[cls_id],
                    "label": self.CLASS_LABELS[cls_id],
                    "confidence": round(float(scores[idx]), 3),
                    "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                })
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections


# ============================================================
# 姿态特征提取（69维）
# ============================================================
POSTURE_LANDMARK_IDS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def extract_posture_features(pose_landmarks):
    """从 MediaPipe Pose 33关键点提取69维姿态特征"""
    lm = pose_landmarks  # list of NormalizedLandmark-like objects (x,y,z,visibility)
    feats = []
    for i in POSTURE_LANDMARK_IDS:
        p = lm[i]
        feats += [p.x, p.y, p.z, getattr(p, "visibility", 1.0)]
    # torso 派生特征
    s11, s12 = lm[11], lm[12]   # 双肩
    h23, h24 = lm[23], lm[24]   # 双髋
    n0 = lm[0]                  # 鼻
    torso_dx = s12.x - s11.x
    torso_dy = s12.y - s11.y
    torso_lean_angle = np.degrees(np.arctan2(torso_dy, torso_dx + 1e-6))
    shoulder_mid = ((s11.x + s12.x) / 2, (s11.y + s12.y) / 2)
    hip_mid = ((h23.x + h24.x) / 2, (h23.y + h24.y) / 2)
    torso_compression = abs(shoulder_mid[1] - hip_mid[1])
    head_elevation = shoulder_mid[1] - n0.y
    head_offset = abs(n0.x - shoulder_mid[0])
    forward_depth = abs(n0.z - shoulder_mid[0] * 0)  # 用 z 深度近似
    shoulder_slope = s11.y - s12.y
    hip_slope = h23.y - h24.y
    feats += [torso_dx, torso_dy, torso_lean_angle, torso_compression,
              head_elevation, head_offset, forward_depth, shoulder_slope, hip_slope]
    return np.array(feats, dtype=np.float32)


# ============================================================
# 行为时序特征（15维，12帧窗口）
# ============================================================
def _pose_body_center(pose):
    """Compute normalized torso center (x, y) for either Landmark list or pose dict."""
    if pose is None:
        return None
    if isinstance(pose, dict):
        keys = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
        pts = [(pose[k]["x"], pose[k]["y"]) for k in keys if k in pose]
        if not pts:
            pts = [(v["x"], v["y"]) for v in pose.values() if isinstance(v, dict) and "x" in v and "y" in v]
        if not pts:
            return None
        return (
            float(sum(p[0] for p in pts) / len(pts)),
            float(sum(p[1] for p in pts) / len(pts)),
        )
    if len(pose) > 24:
        return (
            float((pose[11].x + pose[12].x + pose[23].x + pose[24].x) / 4.0),
            float((pose[11].y + pose[12].y + pose[23].y + pose[24].y) / 4.0),
        )
    return None


def extract_behavior_features(pose_history, poses_history=None, *, backend=None):
    """pose_history: list of primary pose landmark lists（时间窗口）
    poses_history: optional list of per-frame multi-person pose lists (active when LAB_POSTURE_BACKEND=rtmw)
    返回 15 维行为特征
    """
    n = len(pose_history)
    if n == 0:
        return np.zeros(15, dtype=np.float32)

    wrists = []    # 腕部位置（归一化）
    bodies = []    # 身体中心
    torsos = []    # 躯干角度
    valid = 0

    for pose in pose_history:
        if pose is None:
            continue
        valid += 1
        lm = pose
        lw, rw = (lm[15].x, lm[15].y), (lm[16].x, lm[16].y)
        wrists.append(((lw[0] + rw[0]) / 2, (lw[1] + rw[1]) / 2))
        body_c = ((lm[11].x + lm[12].x + lm[23].x + lm[24].x) / 4,
                  (lm[11].y + lm[12].y + lm[23].y + lm[24].y) / 4)
        bodies.append(body_c)
        # 躯干角：肩中点与髋中点的连线角度
        sh = ((lm[11].x + lm[12].x) / 2, (lm[11].y + lm[12].y) / 2)
        hp = ((lm[23].x + lm[24].x) / 2, (lm[23].y + lm[24].y) / 2)
        torsos.append(np.degrees(np.arctan2(hp[0] - sh[0], hp[1] - sh[1])))

    feats = np.zeros(15, dtype=np.float32)
    feats[0] = 1.0                          # person_count_mean
    feats[1] = 1.0                          # person_count_max
    feats[2] = 2.2                          # minimum_pair_distance (单人场景=默认)
    feats[3] = 0.0                          # pair_approach_speed

    posture_backend = (
        backend if backend is not None else os.environ.get("LAB_POSTURE_BACKEND", "mediapipe")
    ).strip().lower() or "mediapipe"

    if poses_history is not None and posture_backend == "rtmw":
        person_counts = []
        frame_min_dists = []
        for frame_poses in poses_history:
            if not frame_poses:
                person_counts.append(0)
                continue
            centers = [c for c in (_pose_body_center(p) for p in frame_poses) if c is not None]
            person_counts.append(len(centers))
            if len(centers) >= 2:
                pair_dists = [
                    float(np.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1]))
                    for i in range(len(centers))
                    for j in range(i + 1, len(centers))
                ]
                frame_min_dists.append(min(pair_dists))
        if person_counts:
            feats[0] = float(np.mean(person_counts))
            feats[1] = float(np.max(person_counts))
        if frame_min_dists:
            feats[2] = float(np.min(frame_min_dists))
            if len(frame_min_dists) >= 2:
                # Positive when pair distance shrinks between consecutive multi-person frames
                approach_rates = -np.diff(np.asarray(frame_min_dists, dtype=np.float32))
                feats[3] = float(max(0.0, float(np.max(approach_rates))))

    if len(wrists) >= 2:
        w = np.array(wrists)
        speeds = np.sqrt(np.sum(np.diff(w, axis=0) ** 2, axis=1))
        feats[4] = np.max(speeds)           # max_wrist_speed
        feats[5] = np.mean(speeds)          # mean_wrist_speed
    if len(bodies) >= 2:
        b = np.array(bodies)
        body_speeds = np.sqrt(np.sum(np.diff(b, axis=0) ** 2, axis=1))
        feats[6] = np.max(body_speeds)      # max_body_speed
        feats[7] = np.mean(body_speeds)     # mean_body_speed
        feats[8] = np.max(np.abs(np.diff(b[:, 1])))  # max_vertical_speed
    if len(torsos) >= 2:
        feats[9] = np.max(np.abs(torsos))   # max_torso_angle
        feats[10] = np.max(np.abs(np.diff(torsos)))  # max_torso_angle_change
    if len(bodies) >= 2:
        b = np.array(bodies)
        feats[11] = np.max(np.diff(b[:, 1]))  # max_vertical_drop（正值=下落）
        feats[12] = np.max(np.abs(np.diff(b[:, 0])))  # max_horizontal_displacement
    feats[13] = n * 0.2                     # duration_seconds 近似
    feats[14] = valid / max(n, 1)           # valid_frame_ratio
    return feats


# ============================================================
# ST-GCN++ 骨架危险行为模型 (COCO-17 ONNX)
# ============================================================
MP33_TO_COCO17 = (
    0, 2, 5, 7, 8,
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28,
)
_COCO17_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


def _pose_to_coco17(pose):
    """Convert one MediaPipe-33 Landmark list or named pose dict to float32[17, 3]."""
    arr = np.zeros((17, 3), dtype=np.float32)
    if pose is None:
        return arr
    if isinstance(pose, dict):
        for coco_idx, name in enumerate(_COCO17_NAMES):
            pt = pose.get(name)
            if isinstance(pt, dict) and "x" in pt and "y" in pt:
                arr[coco_idx, 0] = float(pt["x"])
                arr[coco_idx, 1] = float(pt["y"])
                arr[coco_idx, 2] = float(pt.get("visibility", pt.get("score", 1.0)))
        return arr
    n = len(pose)
    if n >= 29:
        for coco_idx, mp_idx in enumerate(MP33_TO_COCO17):
            p = pose[mp_idx]
            arr[coco_idx, 0] = float(p.x)
            arr[coco_idx, 1] = float(p.y)
            arr[coco_idx, 2] = float(getattr(p, "visibility", getattr(p, "score", 1.0)))
    elif n == 17:
        for coco_idx in range(17):
            p = pose[coco_idx]
            arr[coco_idx, 0] = float(p.x)
            arr[coco_idx, 1] = float(p.y)
            arr[coco_idx, 2] = float(getattr(p, "visibility", getattr(p, "score", 1.0)))
    return arr


def build_coco17_sequence(pose_history, poses_history=None, *, window_length=12, max_persons=2):
    """Build float32[1, max_persons, window_length, 17, 3] COCO-17 tensor from pose history."""
    seq = np.zeros((1, max_persons, window_length, 17, 3), dtype=np.float32)
    source = poses_history if poses_history is not None and len(poses_history) > 0 else pose_history
    if not source:
        return seq

    frames = list(source)[-window_length:]
    use_multi = poses_history is not None and len(poses_history) > 0
    for t_idx, item in enumerate(frames):
        if use_multi:
            if not item:
                continue
            for p_idx, pose in enumerate(item[:max_persons]):
                seq[0, p_idx, t_idx] = _pose_to_coco17(pose)
        else:
            seq[0, 0, t_idx] = _pose_to_coco17(item)

    # Pad tail with last frame if fewer than window_length frames were supplied
    if len(frames) < window_length:
        for t_idx in range(len(frames), window_length):
            seq[0, :, t_idx] = seq[0, :, len(frames) - 1]
    return seq


class STGCNPPBehavior:
    """ONNXRuntime ST-GCN++ danger behavior classifier returning JsonMLP-compatible 4-tuple."""

    def __init__(self, onnx_path=None, meta_path=None):
        import onnxruntime as ort

        base_dir = MODEL_BASE / "danger" / "behavior"
        self.onnx_path = Path(onnx_path) if onnx_path is not None else base_dir / "stgcnpp-behavior.onnx"
        self.meta_path = Path(meta_path) if meta_path is not None else base_dir / "stgcnpp-behavior.json"
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ST-GCN++ ONNX model not found: {self.onnx_path}")
        self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self.classes = meta["classes"]
            self.window_length = int(meta.get("windowLength", 12))
            self.max_persons = int(meta.get("maxPersons", 2))
        else:
            fallback = json.loads((base_dir / "behavior-model.json").read_text(encoding="utf-8"))
            self.classes = fallback["classes"]
            self.window_length = 12
            self.max_persons = 2

    def predict(self, skeleton_or_poses, poses_history=None):
        """Predict danger behavior -> (class_kind, confidence, label, summary)."""
        if isinstance(skeleton_or_poses, np.ndarray):
            arr = np.asarray(skeleton_or_poses, dtype=np.float32)
            if arr.ndim == 4:
                arr = arr[None, ...]
        else:
            arr = build_coco17_sequence(
                skeleton_or_poses,
                poses_history=poses_history,
                window_length=self.window_length,
                max_persons=self.max_persons,
            )
        logits = self.sess.run(None, {self.input_name: arr})[0][0]
        e = np.exp(logits - np.max(logits))
        probs = e / np.sum(e)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        cls = self.classes[idx]
        return cls["kind"], conf, cls.get("label", cls["kind"]), cls.get("summary", "")


# ============================================================
# 模型单例
# ============================================================
_emotion_model = None
_safety_model = None
_posture_model = None
_behavior_model = None
_stgcnpp_behavior_model = None
_face_landmarker = None


def _get_behavior_mlp():
    global _behavior_model
    if _behavior_model is None:
        model_path = MODEL_BASE / "danger" / "behavior" / "behavior-model.json"
        try:
            _behavior_model = JsonMLP(str(model_path))
        except Exception as exc:
            logger.warning("Failed to load behavior MLP model (%s): %s", model_path, exc)
            raise
    return _behavior_model


def _get_behavior_stgcnpp():
    global _stgcnpp_behavior_model
    if _stgcnpp_behavior_model is None:
        onnx_path = MODEL_BASE / "danger" / "behavior" / "stgcnpp-behavior.onnx"
        try:
            _stgcnpp_behavior_model = STGCNPPBehavior()
        except Exception as exc:
            logger.warning("Failed to load ST-GCN++ behavior model (%s): %s", onnx_path, exc)
            raise
    return _stgcnpp_behavior_model


def predict_behavior(pose_history, poses_history=None, *, model_mode=None):
    """Unified behavior prediction supporting LAB_BEHAVIOR_MODEL=mlp|stgcnpp (default: mlp)."""
    mode = (
        model_mode if model_mode is not None else os.environ.get("LAB_BEHAVIOR_MODEL", "mlp")
    ).strip().lower() or "mlp"
    if mode == "mlp":
        model_path = MODEL_BASE / "danger" / "behavior" / "behavior-model.json"
        try:
            feats = extract_behavior_features(pose_history, poses_history=poses_history)
            return _get_behavior_mlp().predict(feats)
        except Exception as exc:
            logger.warning(
                "Behavior inference failed (mode=%s, model=%s): %s",
                mode, model_path, exc,
            )
            raise
    if mode == "stgcnpp":
        model_path = MODEL_BASE / "danger" / "behavior" / "stgcnpp-behavior.onnx"
        try:
            seq = build_coco17_sequence(pose_history, poses_history=poses_history)
            return _get_behavior_stgcnpp().predict(seq)
        except Exception as exc:
            logger.warning(
                "Behavior inference failed (mode=%s, model=%s): %s",
                mode, model_path, exc,
            )
            raise
    logger.warning("Unsupported LAB_BEHAVIOR_MODEL=%r (expected 'mlp' or 'stgcnpp')", mode)
    raise ValueError(f"Unsupported LAB_BEHAVIOR_MODEL: {mode!r} (expected 'mlp' or 'stgcnpp')")


def aggregate_safety_analysis(
    *,
    glove_frames,
    cup_frames,
    posture_risk_frames,
    behavior_windows,
    n_samples,
    behavior_errors=None,
    behavior_windows_succeeded=0,
):
    """Aggregate safety signals while distinguishing behavior-inference failure from 'safe'."""
    errors = list(behavior_errors or [])
    sample_count = n_samples or 1
    has_risk = bool(behavior_windows or len(cup_frames) > 2 or len(posture_risk_frames) > 3)

    if errors:
        behavior_status = "unavailable" if behavior_windows_succeeded == 0 else "degraded"
    else:
        behavior_status = "ok"

    if has_risk:
        status = "risk"
    elif errors:
        status = "degraded"
    else:
        status = "safe"

    return {
        "gloveDetection": {
            "detected": len(glove_frames) > 0,
            "frames": len(glove_frames),
            "coverage": round(len(glove_frames) / sample_count * 100, 1),
            "detail": "防护手套佩戴检测" if len(glove_frames) > 0 else "未检测到防护手套",
        },
        "beverageAlerts": [
            {"time": c["time"], "label": c["label"], "confidence": c["confidence"]}
            for c in cup_frames[:10]
        ],
        "beverageCount": len(cup_frames),
        "postureRisk": {
            "count": len(posture_risk_frames),
            "timeline": [{"time": p["time"], "confidence": p["confidence"]}
                         for p in posture_risk_frames[:10]],
        },
        "behaviorAlerts": behavior_windows[:10],
        "behaviorStatus": behavior_status,
        "behaviorError": errors[0] if errors else None,
        "degraded": bool(errors),
        "status": status,
    }


def load_models():
    global _emotion_model, _safety_model, _posture_model, _behavior_model, _face_landmarker
    if _emotion_model is not None:
        return
    print("Loading emotion & safety models...")
    _emotion_model = EmotionViT()
    _safety_model = SafetyYOLO()
    _posture_model = JsonMLP(str(MODEL_BASE / "danger" / "posture" / "posture-model.json"))
    _behavior_model = JsonMLP(str(MODEL_BASE / "danger" / "behavior" / "behavior-model.json"))
    if os.environ.get("LAB_BEHAVIOR_MODEL", "mlp").strip().lower() == "stgcnpp":
        _get_behavior_stgcnpp()
    if FACE_LANDMARKER_PATH.exists():
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision as mp_vision

        options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            output_face_blendshapes=True,
        )
        _face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        print("  Face action calibration: OK")
    else:
        print(f"  Face action calibration unavailable: {FACE_LANDMARKER_PATH}")
    print("  Emotion ViT + Safety YOLO + Posture/Behavior MLP: OK")


def get_face_features(frame_bgr):
    """Return a face crop and MediaPipe blendshape scores for one frame."""
    if _face_landmarker is None:
        return None, {}

    import cv2
    from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = _face_landmarker.detect(Image(image_format=ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks or not result.face_blendshapes:
        return None, {}

    scores = {
        item.category_name: float(item.score)
        for item in result.face_blendshapes[0]
        if item.category_name
    }
    points = result.face_landmarks[0]
    height, width = frame_bgr.shape[:2]
    xs = np.asarray([float(point.x) for point in points])
    ys = np.asarray([float(point.y) for point in points])
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    face_width = x_max - x_min
    face_height = y_max - y_min
    left = max(0, round((x_min - face_width * 0.28) * width))
    right = min(width, round((x_max + face_width * 0.28) * width))
    top = max(0, round((y_min - face_height * 0.38) * height))
    bottom = min(height, round((y_max + face_height * 0.24) * height))
    if right - left < 30 or bottom - top < 30:
        return None, scores
    return frame_bgr[top:bottom, left:right], scores


def get_face_crop(frame_bgr, pose_landmarks):
    """根据 Pose 关键点裁剪人脸区域"""
    import cv2
    h, w = frame_bgr.shape[:2]
    nose = pose_landmarks[0]
    le, re = pose_landmarks[3], pose_landmarks[6]  # 左右眼外角
    cx = int(nose.x * w)
    cy = int(nose.y * h)
    eye_dist = max(abs((re.x - le.x) * w), 20)
    size = int(eye_dist * 3.2)
    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)
    x2 = min(w, x1 + size)
    y2 = min(h, y1 + size)
    if x2 - x1 < 30 or y2 - y1 < 30:
        return None
    return frame_bgr[y1:y2, x1:x2]
