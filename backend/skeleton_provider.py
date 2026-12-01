"""Unified skeleton & hand perception provider (MediaPipe + RTMW ONNX).

Controlled by LAB_SKELETON_BACKEND (default: "mediapipe").
Maps COCO-WholeBody 133 keypoints to the existing MediaPipe POSE_NAMES (33) and
HAND_NAMES (21) contracts, unlocking multi-person poses while preserving full
backward compatibility with result["pose"] and result["hands"].
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_RTMW_DIR = BACKEND_DIR / "models" / "rtmw"
DEFAULT_DET_MODEL = DEFAULT_RTMW_DIR / "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"
DEFAULT_POSE_MODEL = DEFAULT_RTMW_DIR / "rtmw-m_simcc-cocktail14_pt-ucoco_270e-256x192.onnx"
DET_INPUT_SIZE = (640, 640)
POSE_INPUT_SIZE = (192, 256)

POSE_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

HAND_NAMES = [
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

# Mapping from MediaPipe Pose 33 indices -> COCO-WholeBody 133 indices:
# Body 0..16, Feet 17..22, Face 23..90 (68 pts), Left hand 91..111, Right hand 112..132.
MP_POSE_TO_COCO_WHOLEBODY: tuple[int, ...] = (
    0,    # 0:  nose
    62,   # 1:  left_eye_inner  (face idx 39 -> 23+39)
    1,    # 2:  left_eye
    59,   # 3:  left_eye_outer  (face idx 36 -> 23+36)
    65,   # 4:  right_eye_inner (face idx 42 -> 23+42)
    2,    # 5:  right_eye
    68,   # 6:  right_eye_outer (face idx 45 -> 23+45)
    3,    # 7:  left_ear
    4,    # 8:  right_ear
    71,   # 9:  mouth_left      (face idx 48 -> 23+48)
    77,   # 10: mouth_right     (face idx 54 -> 23+54)
    5,    # 11: left_shoulder
    6,    # 12: right_shoulder
    7,    # 13: left_elbow
    8,    # 14: right_elbow
    9,    # 15: left_wrist
    10,   # 16: right_wrist
    108,  # 17: left_pinky      (left hand pinky_mcp)
    129,  # 18: right_pinky     (right hand pinky_mcp)
    96,   # 19: left_index      (left hand index_mcp)
    117,  # 20: right_index     (right hand index_mcp)
    95,   # 21: left_thumb      (left hand thumb_tip)
    116,  # 22: right_thumb     (right hand thumb_tip)
    11,   # 23: left_hip
    12,   # 24: right_hip
    13,   # 25: left_knee
    14,   # 26: right_knee
    15,   # 27: left_ankle
    16,   # 28: right_ankle
    19,   # 29: left_heel
    22,   # 30: right_heel
    17,   # 31: left_foot_index (left_big_toe)
    20,   # 32: right_foot_index (right_big_toe)
)

LEFT_HAND_START = 91
RIGHT_HAND_START = 112


@dataclass(slots=True)
class Landmark:
    """MediaPipe NormalizedLandmark-compatible point for posture/behavior pipelines."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 0.0


def _resolve_ort_device(device: str | None = None) -> str:
    if device:
        return device.strip().lower()
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _person_sort_key(person_kpts: np.ndarray, person_scores: np.ndarray, min_score: float) -> float:
    """Rank detected persons so the primary foreground operator comes first (largest bbox area)."""
    body_pts = person_kpts[:17]
    body_scrs = person_scores[:17]
    valid = (body_scrs >= min_score) & np.isfinite(body_pts[:, 0]) & np.isfinite(body_pts[:, 1])
    if int(valid.sum()) < 2:
        return float(np.nanmean(body_scrs)) if body_scrs.size else 0.0
    pts = body_pts[valid]
    span = pts.max(axis=0) - pts.min(axis=0)
    return float(max(span[0], 1.0) * max(span[1], 1.0))


def wholebody_to_skeleton(
    keypoints: np.ndarray,
    scores: np.ndarray,
    width: int,
    height: int,
    *,
    min_pose_score: float = 0.3,
    min_hand_score: float = 0.3,
    min_hand_points: int = 3,
) -> tuple[dict[str, Any], list[list[Landmark]]]:
    """Convert COCO-WholeBody 133 output to backend pose/poses/hands dict + 33-pt Landmarks."""
    kpts = np.asarray(keypoints, dtype=np.float32)
    scrs = np.asarray(scores, dtype=np.float32)
    if width <= 0 or height <= 0 or kpts.ndim != 3 or scrs.ndim != 2 or kpts.shape[0] == 0 or kpts.shape[1] < 133:
        return {"pose": None, "poses": [], "hands": []}, []

    order = sorted(
        range(kpts.shape[0]),
        key=lambda idx: _person_sort_key(kpts[idx], scrs[idx], min_pose_score),
        reverse=True,
    )

    inv_w = 1.0 / float(width)
    inv_h = 1.0 / float(height)
    poses: list[dict[str, dict[str, float]]] = []
    hands: list[dict[str, Any]] = []
    landmarks_list: list[list[Landmark]] = []

    for person_rank, idx in enumerate(order):
        p_kpts = kpts[idx]
        p_scrs = scrs[idx]

        pose_dict: dict[str, dict[str, float]] = {}
        mp_lms: list[Landmark] = []
        for mp_i, coco_i in enumerate(MP_POSE_TO_COCO_WHOLEBODY):
            raw_x, raw_y = float(p_kpts[coco_i, 0]), float(p_kpts[coco_i, 1])
            vis = float(p_scrs[coco_i]) if np.isfinite(p_scrs[coco_i]) else 0.0
            nx = float(np.clip(raw_x * inv_w, 0.0, 1.0)) if np.isfinite(raw_x) else 0.0
            ny = float(np.clip(raw_y * inv_h, 0.0, 1.0)) if np.isfinite(raw_y) else 0.0
            mp_lms.append(Landmark(x=nx, y=ny, z=0.0, visibility=vis))
            if vis >= min_pose_score and np.isfinite(raw_x) and np.isfinite(raw_y):
                pose_dict[POSE_NAMES[mp_i]] = {
                    "x": round(nx, 3),
                    "y": round(ny, 3),
                    "vis": round(vis, 3),
                }
        if pose_dict:
            poses.append(pose_dict)
            landmarks_list.append(mp_lms)

        for side, start in (("Left", LEFT_HAND_START), ("Right", RIGHT_HAND_START)):
            h_pts = p_kpts[start : start + 21]
            h_scrs = p_scrs[start : start + 21]
            valid = (h_scrs >= min_hand_score) & np.isfinite(h_pts[:, 0]) & np.isfinite(h_pts[:, 1])
            if int(valid.sum()) >= min_hand_points:
                hand_lms: dict[str, dict[str, float]] = {}
                for j, name in enumerate(HAND_NAMES):
                    if valid[j]:
                        hand_lms[name] = {
                            "x": round(float(np.clip(h_pts[j, 0] * inv_w, 0.0, 1.0)), 3),
                            "y": round(float(np.clip(h_pts[j, 1] * inv_h, 0.0, 1.0)), 3),
                        }
                hands.append({"side": side, "landmarks": hand_lms, "personIndex": person_rank})

    return {
        "pose": poses[0] if poses else None,
        "poses": poses,
        "hands": hands,
    }, landmarks_list


class SkeletonProvider:
    """Abstract skeleton & hand detection interface."""

    backend_name: str = "base"

    def detect(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        raise NotImplementedError

    def detect_pose_landmarks(self, frame_bgr: np.ndarray) -> list[list[Any]]:
        raise NotImplementedError

    def has_hands(self, frame_bgr: np.ndarray) -> bool:
        return bool(self.detect(frame_bgr).get("hands"))


class MediaPipeProvider(SkeletonProvider):
    """MediaPipe PoseLandmarker + HandLandmarker provider (default backward-compatible backend)."""

    backend_name = "mediapipe"

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        pose_lm=None,
        hand_lm=None,
        min_pose_visibility: float = 0.5,
    ) -> None:
        self.min_pose_visibility = float(min_pose_visibility)
        if pose_lm is not None or hand_lm is not None:
            self.pose_lm = pose_lm
            self.hand_lm = hand_lm
            return

        from mediapipe.tasks.python import BaseOptions, vision as mp_vision
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

        resolved_dir = Path(model_dir) if model_dir is not None else (BACKEND_DIR / "models" / "skeleton_models")
        pose_opt = mp_vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_dir / "pose_landmarker.task")),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_poses=3,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        hand_opt = mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_dir / "hand_landmarker.task")),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.pose_lm = mp_vision.PoseLandmarker.create_from_options(pose_opt)
        self.hand_lm = mp_vision.HandLandmarker.create_from_options(hand_opt)

    @staticmethod
    def _to_mp_image(frame_bgr: np.ndarray):
        from mediapipe.tasks.python.vision.core.image import Image as MPImage, ImageFormat as MPImageFormat

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return MPImage(image_format=MPImageFormat.SRGB, data=frame_rgb)

    def detect(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        mp_image = self._to_mp_image(frame_bgr)
        poses: list[dict[str, dict[str, float]]] = []
        hands: list[dict[str, Any]] = []

        if self.pose_lm is not None:
            try:
                pr = self.pose_lm.detect(mp_image)
                if pr.pose_landmarks:
                    for plm in pr.pose_landmarks:
                        pose_data = {}
                        for i, name in enumerate(POSE_NAMES):
                            lm = plm[i]
                            if lm.visibility > self.min_pose_visibility:
                                pose_data[name] = {
                                    "x": round(lm.x, 3),
                                    "y": round(lm.y, 3),
                                    "vis": round(lm.visibility, 3),
                                }
                        if pose_data:
                            poses.append(pose_data)
            except Exception:
                pass

        if self.hand_lm is not None:
            try:
                hr = self.hand_lm.detect(mp_image)
                if hr.hand_landmarks:
                    for i, hlm in enumerate(hr.hand_landmarks):
                        side = hr.handedness[i][0].category_name
                        hand_data = {"side": side, "landmarks": {}}
                        for j, name in enumerate(HAND_NAMES):
                            lm = hlm[j]
                            hand_data["landmarks"][name] = {"x": round(lm.x, 3), "y": round(lm.y, 3)}
                        hands.append(hand_data)
            except Exception:
                pass

        return {
            "pose": poses[0] if poses else None,
            "poses": poses,
            "hands": hands,
        }

    def detect_pose_landmarks(self, frame_bgr: np.ndarray) -> list[list[Any]]:
        if self.pose_lm is None:
            return []
        try:
            pr = self.pose_lm.detect(self._to_mp_image(frame_bgr))
            return list(pr.pose_landmarks) if pr.pose_landmarks else []
        except Exception:
            return []

    def has_hands(self, frame_bgr: np.ndarray) -> bool:
        if self.hand_lm is None:
            return False
        try:
            hr = self.hand_lm.detect(self._to_mp_image(frame_bgr))
            return bool(hr.hand_landmarks)
        except Exception:
            return False


class RTMWProvider(SkeletonProvider):
    """Offline rtmlib Wholebody (YOLOX-m + RTMW-m 133-pt) multi-person provider."""

    backend_name = "rtmw"

    def __init__(
        self,
        *,
        det_model: Path | str | None = None,
        pose_model: Path | str | None = None,
        device: str | None = None,
        model=None,
        min_pose_score: float = 0.3,
        min_hand_score: float = 0.3,
        min_hand_points: int = 3,
    ) -> None:
        self.min_pose_score = float(min_pose_score)
        self.min_hand_score = float(min_hand_score)
        self.min_hand_points = int(min_hand_points)
        if model is not None:
            self._model = model
            return

        det_path = Path(det_model) if det_model is not None else DEFAULT_DET_MODEL
        pose_path = Path(pose_model) if pose_model is not None else DEFAULT_POSE_MODEL
        missing = [str(p) for p in (det_path, pose_path) if not p.is_file() or p.stat().st_size == 0]
        if missing:
            raise FileNotFoundError(f"缺少 RTMW 离线 ONNX 权重：{'; '.join(missing)}")

        from rtmlib import Wholebody

        self._model = Wholebody(
            det=str(det_path),
            det_input_size=DET_INPUT_SIZE,
            pose=str(pose_path),
            pose_input_size=POSE_INPUT_SIZE,
            backend="onnxruntime",
            device=_resolve_ort_device(device),
        )

    def _infer(self, frame_bgr: np.ndarray) -> tuple[dict[str, Any], list[list[Landmark]]]:
        if frame_bgr is None or frame_bgr.ndim < 2:
            return {"pose": None, "poses": [], "hands": []}, []
        height, width = frame_bgr.shape[:2]
        keypoints, scores = self._model(frame_bgr)
        return wholebody_to_skeleton(
            keypoints,
            scores,
            width,
            height,
            min_pose_score=self.min_pose_score,
            min_hand_score=self.min_hand_score,
            min_hand_points=self.min_hand_points,
        )

    def detect(self, frame_bgr: np.ndarray) -> dict[str, Any]:
        result, _ = self._infer(frame_bgr)
        return result

    def detect_pose_landmarks(self, frame_bgr: np.ndarray) -> list[list[Landmark]]:
        _, landmarks_list = self._infer(frame_bgr)
        return landmarks_list

    def has_hands(self, frame_bgr: np.ndarray) -> bool:
        result, _ = self._infer(frame_bgr)
        return bool(result["hands"])


def get_skeleton_provider(backend: str | None = None, **kwargs) -> SkeletonProvider:
    """Instantiate MediaPipeProvider or RTMWProvider based on LAB_SKELETON_BACKEND."""
    raw = backend if backend is not None else os.environ.get("LAB_SKELETON_BACKEND", "mediapipe")
    name = (raw or "mediapipe").strip().lower()
    if name == "mediapipe":
        return MediaPipeProvider(**kwargs)
    if name == "rtmw":
        rtmw_kwargs = {k: v for k, v in kwargs.items() if k != "model_dir"}
        return RTMWProvider(**rtmw_kwargs)
    raise ValueError(f"Unsupported skeleton backend: {name!r} (expected 'mediapipe' or 'rtmw')")
