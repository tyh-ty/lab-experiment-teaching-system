"""
情感识别 + 实验室安全检测模块
    - 情感: C盘七类 ViT-S/16 INT8 ONNX（7类原始中文标签）
- 安全物品: YOLO11n ONNX (防护手套/水杯饮料瓶)
- 危险动作: 时序MLP (12帧窗口 → 打架/推搡/摔倒/奔跑)
- 姿态风险: MLP (69维姿态特征 → 直立/操作弯腰/姿态风险)

输入: 视频帧 + MediaPipe Pose 关键点序列
输出: emotionAnalysis + safetyAnalysis 两个结果块
"""

import json
import numpy as np
from pathlib import Path

MODEL_BASE = Path(__file__).parent / "emotion_danger"
FACE_LANDMARKER_PATH = Path(__file__).parent / "models" / "face_landmarker.task"
YUNET_FACE_DETECTOR_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"

# 与 C:\Users\TYH\Documents\ChatGPT\情感识别 保持相同的输出顺序。
MODEL_EMOTION_KEYS = (
    "anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"
)
MODEL_EMOTION_LABELS = {
    "anger": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happiness": "开心",
    "neutral": "中性",
    "sadness": "悲伤",
    "surprise": "惊讶",
}

EMOTION_KEYS = ("calm", "happy", "surprised", "tense", "uncomfortable")
EMOTION_LABELS = {
    "calm": "平静或专注",
    "happy": "愉悦表情",
    "surprised": "惊讶表情",
    "tense": "紧张表情候选",
    "uncomfortable": "负向表情候选",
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
        target_happy = max(probs["happy"], 0.55 + 0.30 * smile_certainty)
        other_total = max(1e-8, 1.0 - probs["happy"])
        remaining = max(0.0, 1.0 - target_happy)
        for key in EMOTION_KEYS:
            if key != "happy":
                probs[key] = probs[key] / other_total * remaining
        probs["happy"] = target_happy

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
class EmotionViT:
    """C盘七类 ViT-S/16 模型，使用 YuNet 方形人脸裁剪。"""

    IMAGE_SIZE = 224
    FACE_SCORE_THRESHOLD = 0.50

    def __init__(self):
        import cv2
        import onnxruntime as ort

        model_path = MODEL_BASE / "emotion" / "vit_emotion_seven_int8.onnx"
        if not model_path.exists():
            raise FileNotFoundError(f"Seven-class emotion model not found: {model_path}")
        self.sess = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        self.face_detector = None
        if YUNET_FACE_DETECTOR_PATH.exists():
            self.face_detector = cv2.FaceDetectorYN.create(
                str(YUNET_FACE_DETECTOR_PATH),
                "",
                (320, 320),
                self.FACE_SCORE_THRESHOLD,
                0.3,
                5000,
            )

    def predict(self, face_bgr):
        """方形人脸 BGR → (七类 kind, label, confidence, probabilities)。"""
        import cv2

        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Empty face crop")
        source_height, source_width = face_bgr.shape[:2]
        interpolation = (
            cv2.INTER_AREA
            if source_width >= self.IMAGE_SIZE and source_height >= self.IMAGE_SIZE
            else cv2.INTER_LINEAR
        )
        img = cv2.resize(face_bgr, (self.IMAGE_SIZE, self.IMAGE_SIZE), interpolation=interpolation)
        # 必须与 C 盘版本完全一致：灰度图重复到三个通道后做 ImageNet 归一化。
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        x = img.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / \
            np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = x.transpose(2, 0, 1)[None]  # [1,3,224,224]
        logits = self.sess.run([self.output_name], {self.input_name: x})[0][0]
        probs = np.exp(logits - np.max(logits))
        probs = probs / probs.sum()
        idx = int(np.argmax(probs))
        kind = MODEL_EMOTION_KEYS[idx]
        probabilities = {
            key: round(float(probs[index]), 6)
            for index, key in enumerate(MODEL_EMOTION_KEYS)
        }
        return kind, MODEL_EMOTION_LABELS[kind], float(probs[idx]), probabilities

    @staticmethod
    def _square_face_box(x, y, width, height, image_width, image_height):
        side = int(round(max(width, height) * 1.45))
        center_x = x + width / 2
        center_y = y + height / 2
        left = max(0, int(round(center_x - side / 2)))
        top = max(0, int(round(center_y - side / 2)))
        right = min(image_width, left + side)
        bottom = min(image_height, top + side)
        left = max(0, right - side)
        top = max(0, bottom - side)
        return left, top, right - left, bottom - top

    def _largest_yunet_crop(self, frame_bgr):
        if self.face_detector is None:
            return None
        height, width = frame_bgr.shape[:2]
        self.face_detector.setInputSize((width, height))
        _, raw_faces = self.face_detector.detect(frame_bgr)
        if raw_faces is None:
            return None
        faces = [face for face in raw_faces if face[2] >= 24 and face[3] >= 24]
        if not faces:
            return None
        x, y, face_width, face_height = max(
            faces, key=lambda face: float(face[2] * face[3])
        )[:4]
        left, top, crop_width, crop_height = self._square_face_box(
            int(round(x)), int(round(y)), int(round(face_width)), int(round(face_height)), width, height
        )
        crop = frame_bgr[top:top + crop_height, left:left + crop_width]
        return crop if crop.size else None

    def predict_frame(self, frame_bgr):
        """按 C 盘版本先用 YuNet 定位最大人脸，再执行七类分类。"""
        crop = self._largest_yunet_crop(frame_bgr)
        return self.predict(crop) if crop is not None else None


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

    def detect(self, frame_bgr):
        """返回 [{class, label, confidence, bbox}]"""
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

        detections = []
        # 解码: cxcywh + 2 classes
        for i in range(8400):
            cx, cy, bw, bh = out[0, i], out[1, i], out[2, i], out[3, i]
            cls_scores = out[4:, i]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            threshold = self.THRESHOLDS.get(cls_id, 0.5)
            if conf < threshold:
                continue
            # 映射回原图
            x1 = (cx - bw / 2) / scale
            y1 = (cy - bh / 2) / scale
            x2 = (cx + bw / 2) / scale
            y2 = (cy + bh / 2) / scale
            detections.append({
                "class": self.CLASSES[cls_id],
                "label": self.CLASS_LABELS[cls_id],
                "confidence": round(conf, 3),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })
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
def extract_behavior_features(pose_history):
    """pose_history: list of pose landmark lists（时间窗口）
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
# 模型单例
# ============================================================
_emotion_model = None
_safety_model = None
_posture_model = None
_behavior_model = None
_face_landmarker = None


def load_models():
    global _emotion_model, _safety_model, _posture_model, _behavior_model, _face_landmarker
    if _emotion_model is not None:
        return
    print("Loading emotion & safety models...")
    _emotion_model = EmotionViT()
    _safety_model = SafetyYOLO()
    _posture_model = JsonMLP(str(MODEL_BASE / "danger" / "posture" / "posture-model.json"))
    _behavior_model = JsonMLP(str(MODEL_BASE / "danger" / "behavior" / "behavior-model.json"))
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
