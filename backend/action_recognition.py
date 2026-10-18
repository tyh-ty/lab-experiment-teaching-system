"""Run a semantic temporal action model, then assemble steps and score evidence."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from action_features import apply_feature_schema, geometry_passes, intersection_over_union, is_face_false_positive_hand
from action_pipeline import evaluate_actions

MODEL_ROOT = Path(__file__).parent / "models"
REGISTRY = MODEL_ROOT / "actions" / "registry.json"


def _session_options(ort):
    # Bound small-model inference threads so they do not starve MediaPipe.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return options


def capabilities():
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return [{"experimentId": key, "name": item["name"], "status": "provisional",
             "available": all((MODEL_ROOT / item["directory"] / name).is_file()
                              for name in ("action.onnx", "detector.onnx", "detector-config.json")),
             "note": "本地候选模型，分数需复核；仅评价步骤完成与顺序"}
            for key, item in registry.items()]


def encode_landmarks(pose, hands, objects):
    """33 pose xy zv + 2 x 21 hand xyz + hand flags + 5 object boxes."""
    features = np.zeros(285, np.float32)
    for index, point in enumerate(pose[:33]):
        features[index * 4:index * 4 + 4] = (
            np.clip(point.x, 0, 1), np.clip(point.y, 0, 1),
            np.clip(point.z, -1, 1), np.clip(point.visibility, 0, 1))
    encoded_hands = []
    for hand in hands:
        if len(hand) != 21:
            continue
        values = np.array([[np.clip(p.x, 0, 1), np.clip(p.y, 0, 1), np.clip(p.z, -1, 1)]
                           for p in hand], dtype=np.float32).flatten()
        if not is_face_false_positive_hand(values, features[:132]):
            encoded_hands.append(values)
    encoded_hands.sort(key=lambda hand: float(hand[0]))
    for index, values in enumerate(encoded_hands[:2]):
        features[132 + index * 63:195 + index * 63] = values
        features[258 + index] = 1
    features[260:] = objects
    return features


class ObjectFeatures:
    def __init__(self, directory):
        import onnxruntime as ort
        self.config = json.loads((directory / "detector-config.json").read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(str(directory / "detector.onnx"), sess_options=_session_options(ort), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def encode(self, image):
        height, width = image.shape[:2]
        scale = min(640 / width, 640 / height)
        resized_width, resized_height = round(width * scale), round(height * scale)
        pad_x, pad_y = (640 - resized_width) // 2, (640 - resized_height) // 2
        canvas = np.full((640, 640, 3), self.config["input"]["padValue"], np.uint8)
        canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = cv2.resize(image, (resized_width, resized_height))
        tensor = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None] / 255
        output = self.session.run(None, {self.input_name: tensor})[0][0]
        scores = output[4:]
        classes = scores.argmax(axis=0)
        confidences = scores.max(axis=0)
        candidates = []
        for index in np.flatnonzero(confidences >= self.config["defaultConfidenceThreshold"]):
            category = int(classes[index])
            config = self.config["classes"][category]
            confidence = float(confidences[index])
            if confidence < config.get("minimumConfidence", 0):
                continue
            x, y, box_width, box_height = output[:4, index]
            box = np.clip(np.array([
                (x - box_width / 2 - pad_x) / scale / width,
                (y - box_height / 2 - pad_y) / scale / height,
                (x + box_width / 2 - pad_x) / scale / width,
                (y + box_height / 2 - pad_y) / scale / height,
            ]), 0, 1)
            if geometry_passes(config, box):
                candidates.append((confidence, category, box))
        kept = []
        for candidate in sorted(candidates, key=lambda item: -item[0]):
            if not any(candidate[1] == item[1] and intersection_over_union(candidate[2], item[2]) > self.config["nms"]["iouThreshold"] for item in kept):
                kept.append(candidate)
        features = np.zeros(25, np.float32)
        for confidence, category, box in kept:
            offset = category * 5
            if confidence <= features[offset]:
                continue
            features[offset:offset + 5] = (confidence, (box[0] + box[2]) / 2,
                                         (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1])
        return features


class ActionRecognizer:
    def __init__(self, experiment_id):
        registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
        entry = registry.get(experiment_id)
        self.experiment_id = experiment_id
        self.supported = entry is not None
        self.directory = MODEL_ROOT / entry["directory"] if entry else None
        self.config = json.loads((self.directory / "action-config.json").read_text(encoding="utf-8")) if entry else None
        self.rubric = self.config["rubric"] if entry else None
        self.session = None

    def load(self):
        import onnxruntime as ort
        if not self.supported:
            raise ValueError("此实验没有配置语义动作模型")
        if self.session is not None:
            return
        model = self.directory / "action.onnx"
        if not model.is_file():
            raise ValueError("缺少动作模型，请先运行 tools/install_action_models.py")
        for filename, asset in self.config["assets"].items():
            installed = self.directory / filename
            if not installed.is_file() or hashlib.sha256(installed.read_bytes()).hexdigest() != asset["sha256"]:
                raise ValueError("动作或器材模型校验失败，请重新安装配套模型")
        if (len(self.config["actionIds"]) != len(self.config["labels"])
                or len(set(self.config["actionIds"])) != len(self.config["actionIds"])
                or any(label.startswith("实验步骤") for label in self.config["labels"])):
            raise ValueError("动作模型必须提供独立的语义动作标签")
        session = ort.InferenceSession(str(model), sess_options=_session_options(ort), providers=["CPUExecutionProvider"])
        expected = [1, 285, self.config["input"]["sequenceLength"]]
        if session.get_inputs()[0].shape != expected or session.get_outputs()[0].shape != [1, len(self.config["labels"])]:
            raise ValueError("动作模型输入输出与语义标签配置不匹配")
        self.session = session

    def predict(self, window, timestamp):
        self.load()
        if window.shape != (self.config["input"]["sequenceLength"], 285) or not np.isfinite(window).all():
            raise ValueError("动作特征维度错误或包含无效数值")
        transformed = apply_feature_schema(window, self.config["featureSchema"])
        tensor = transformed.T.astype(np.float32, copy=False)[None]
        logits = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0][0]
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        confidence = float(probabilities[index])
        margin = confidence - float(np.partition(probabilities, -2)[-2])
        visibility = (window[:, :132].reshape(-1, 33, 4)[:, :, 3] > .3).sum(axis=1) >= 6
        hands = window[:, 258:260].max(axis=1) > 0
        visible_ratio = float(np.mean(visibility | hands))
        accepted = bool(confidence >= self.config["minimumConfidence"] and margin >= .15 and visible_ratio >= .5)
        return {"time": round(timestamp, 3), "actionId": self.config["actionIds"][index],
                "label": self.config["labels"][index], "confidence": confidence,
                "accepted": accepted, "probabilities": [float(p) for p in probabilities]}

    def analyze_video(self, path, progress=None):
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("视频无法读取，请检查格式与文件内容")
            fps, frame_count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps < 10 or frame_count <= 0:
                raise ValueError("动作模型需要帧率不低于 10 FPS 的有效视频")
            if not self.supported:
                return evaluate_actions([], None)
            self.load()
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            objects = ObjectFeatures(self.directory)
            with ExitStack() as stack:
                pose = stack.enter_context(vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(MODEL_ROOT / "pose_landmarker.task")),
                    running_mode=vision.RunningMode.VIDEO, num_poses=1)))
                hands = stack.enter_context(vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(MODEL_ROOT / "hand_landmarker.task")),
                    running_mode=vision.RunningMode.VIDEO, num_hands=2)))
                sequence_length = self.config["input"]["sequenceLength"]
                window = deque(maxlen=sequence_length)
                predictions, index, sample_index, next_time = [], 0, 0, 0.0
                object_features = np.zeros(25, np.float32)
                while cap.grab():
                    timestamp = index / fps
                    index += 1
                    if timestamp + 1e-6 < next_time:
                        continue
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError("读取视频帧失败")
                    next_time = (sample_index + 1) / 10
                    sample_index += 1
                    # Training samples at 10 FPS, object evidence at 5 FPS.
                    if sample_index % 2 == 1:
                        object_features = objects.encode(image)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    timestamp_ms = round(timestamp * 1000)
                    pose_result = pose.detect_for_video(mp_image, timestamp_ms)
                    hand_result = hands.detect_for_video(mp_image, timestamp_ms)
                    features = encode_landmarks(pose_result.pose_landmarks[0] if pose_result.pose_landmarks else [],
                                                hand_result.hand_landmarks, object_features)
                    window.append(features)
                    if len(window) == sequence_length:
                        predictions.append(self.predict(np.array(window), timestamp))
                    if progress and sample_index % 30 == 0:
                        progress(min(85, round(index / frame_count * 85)), f"动作识别：{timestamp:.1f} / {frame_count / fps:.1f} 秒")
            if progress:
                progress(90, "独立动作分段、步骤聚合与证据评分中...")
            result = evaluate_actions(predictions, self.rubric, minimum_confidence=self.config["minimumConfidence"], total_samples=sample_index)
            result.update({"experiment": self.experiment_id, "totalFrames": frame_count, "fps": fps,
                           "recognition": {"modelSha256": self.config["sha256"], "labels": self.config["labels"],
                                           "featureSchema": self.config["featureSchema"], "modelStatus": "prototype",
                                           "limitations": self.config["limitations"]}})
            return result
        finally:
            cap.release()
