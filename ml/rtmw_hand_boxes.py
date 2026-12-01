"""In-process GPU ONNX hand-box extraction via rtmlib Wholebody (COCO-WholeBody 133).

Drop-in replacement for the .venv-mediapipe subprocess in ml/extract_hand_boxes.py.
Loads strictly offline ONNX weights from backend/models/rtmw/ (CUDA preferred, CPU
fallback) and extracts normalized [x0, y0, x1, y1] float32 union boxes across all
detected people's left (91:112) and right (112:133) hands.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

try:
    from extract_hand_boxes import SEARCH_EVERY, union_box
except ImportError:  # pragma: no cover - package-style import fallback
    from ml.extract_hand_boxes import SEARCH_EVERY, union_box

ROOT = Path(__file__).resolve().parents[1]
RTMW_DIR = ROOT / "backend/models/rtmw"
DEFAULT_DET_MODEL = RTMW_DIR / "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"
DEFAULT_POSE_MODEL = RTMW_DIR / "rtmw-m_simcc-cocktail14_pt-ucoco_270e-256x192.onnx"
DET_INPUT_SIZE = (640, 640)
POSE_INPUT_SIZE = (192, 256)

LEFT_HAND_SLICE = slice(91, 112)
RIGHT_HAND_SLICE = slice(112, 133)
MINIMUM_KEYPOINT_CONFIDENCE = 0.3
MINIMUM_HAND_POINTS = 3
VALID_BACKENDS = ("mediapipe", "rtmw")

_MODEL_CACHE: dict[tuple[str, str, str], object] = {}


def hand_box_backend(override: str | None = None) -> str:
    """Resolve active hand-box backend from override or LAB_HAND_BOX_BACKEND (default mediapipe)."""
    raw = override if override is not None else os.environ.get("LAB_HAND_BOX_BACKEND", "mediapipe")
    backend = (raw or "mediapipe").strip().lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported hand box backend: {backend!r} (expected one of {VALID_BACKENDS})")
    return backend


def resolve_device(device: str | None = None) -> str:
    """Prefer CUDA when onnxruntime exposes CUDAExecutionProvider, otherwise fall back to CPU."""
    if device:
        return device.strip().lower()
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def get_wholebody_model(
    det_model: Path | str | None = None,
    pose_model: Path | str | None = None,
    device: str | None = None,
):
    """Load and cache an offline rtmlib.Wholebody instance using local ONNX weights."""
    det_path = Path(det_model) if det_model is not None else DEFAULT_DET_MODEL
    pose_path = Path(pose_model) if pose_model is not None else DEFAULT_POSE_MODEL
    missing = [str(p) for p in (det_path, pose_path) if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"缺少 RTMW 离线 ONNX 权重：{'; '.join(missing)}")

    resolved_device = resolve_device(device)
    cache_key = (str(det_path.resolve()), str(pose_path.resolve()), resolved_device)
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if resolved_device == "cuda":
        try:
            import torch  # noqa: F401 - preload CUDA 12 / cuDNN 9 DLLs for onnxruntime-gpu on Windows
        except Exception:
            pass

    from rtmlib import Wholebody

    model = Wholebody(
        det=str(det_path),
        det_input_size=DET_INPUT_SIZE,
        pose=str(pose_path),
        pose_input_size=POSE_INPUT_SIZE,
        backend="onnxruntime",
        device=resolved_device,
    )
    _MODEL_CACHE[cache_key] = model
    return model


def extract_hands_from_wholebody(
    keypoints: np.ndarray,
    scores: np.ndarray,
    width: int,
    height: int,
    *,
    min_score: float = MINIMUM_KEYPOINT_CONFIDENCE,
    min_points: int = MINIMUM_HAND_POINTS,
) -> list[list[tuple[float, float]]]:
    """Extract normalized hand point lists from COCO-WholeBody 133 keypoints across all people."""
    if width <= 0 or height <= 0:
        return []
    kpts = np.asarray(keypoints, dtype=np.float32)
    scrs = np.asarray(scores, dtype=np.float32)
    if kpts.ndim != 3 or scrs.ndim != 2 or kpts.shape[0] == 0 or kpts.shape[1] < 133:
        return []

    hands: list[list[tuple[float, float]]] = []
    inv_w = 1.0 / float(width)
    inv_h = 1.0 / float(height)
    for person_kpts, person_scores in zip(kpts, scrs):
        for hand_slice in (LEFT_HAND_SLICE, RIGHT_HAND_SLICE):
            pts = person_kpts[hand_slice]
            conf = person_scores[hand_slice]
            valid = (conf >= min_score) & np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
            if int(valid.sum()) >= min_points:
                valid_pts = pts[valid]
                hands.append([(float(x) * inv_w, float(y) * inv_h) for x, y in valid_pts])
    return hands


def wholebody_to_union_box(
    keypoints: np.ndarray,
    scores: np.ndarray,
    width: int,
    height: int,
    *,
    min_score: float = MINIMUM_KEYPOINT_CONFIDENCE,
    min_points: int = MINIMUM_HAND_POINTS,
) -> np.ndarray:
    """Convert Wholebody output to normalized [x0, y0, x1, y1] float32 (NaN if no hands)."""
    hands = extract_hands_from_wholebody(
        keypoints, scores, width, height, min_score=min_score, min_points=min_points
    )
    return union_box(hands)


def infer_frame_box(
    frame: np.ndarray,
    *,
    model=None,
    min_score: float = MINIMUM_KEYPOINT_CONFIDENCE,
    min_points: int = MINIMUM_HAND_POINTS,
    color_order: str = "bgr",
) -> np.ndarray:
    """Infer a single frame's normalized hand union box [4] float32."""
    if frame is None or frame.ndim < 2:
        return np.full(4, np.nan, np.float32)
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if color_order.lower() == "rgb" else frame
    height, width = image.shape[:2]
    wholebody = model if model is not None else get_wholebody_model()
    keypoints, scores = wholebody(image)
    return wholebody_to_union_box(
        keypoints, scores, width, height, min_score=min_score, min_points=min_points
    )


def extract_boxes_from_frames(
    frames: Sequence[np.ndarray] | Iterable[np.ndarray],
    *,
    search_every: int = SEARCH_EVERY,
    min_score: float = MINIMUM_KEYPOINT_CONFIDENCE,
    min_points: int = MINIMUM_HAND_POINTS,
    model=None,
    color_order: str = "bgr",
) -> np.ndarray:
    """In-memory frame-sequence hand box extractor (no temporary JPEGs required)."""
    step = max(1, int(search_every))
    wholebody = model if model is not None else get_wholebody_model()
    boxes: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        if index % step == 0:
            boxes.append(
                infer_frame_box(
                    frame,
                    model=wholebody,
                    min_score=min_score,
                    min_points=min_points,
                    color_order=color_order,
                )
            )
        else:
            boxes.append(np.full(4, np.nan, np.float32))
    if not boxes:
        return np.zeros((0, 4), np.float32)
    return np.stack(boxes).astype(np.float32)


def extract_boxes_from_paths(
    paths: Sequence[Path],
    *,
    search_every: int = SEARCH_EVERY,
    min_score: float = MINIMUM_KEYPOINT_CONFIDENCE,
    min_points: int = MINIMUM_HAND_POINTS,
    model=None,
) -> np.ndarray:
    """Extract [N, 4] float32 normalized hand boxes from saved JPEG frame paths."""
    step = max(1, int(search_every))
    boxes = np.full((len(paths), 4), np.nan, np.float32)
    if not paths:
        return boxes
    wholebody = model if model is not None else get_wholebody_model()
    for index in range(0, len(paths), step):
        image = cv2.imread(str(paths[index]))
        if image is None:
            raise ValueError(f"Unreadable frame {paths[index]}")
        boxes[index] = infer_frame_box(
            image, model=wholebody, min_score=min_score, min_points=min_points
        )
    return boxes


def extract_boxes_from_dir(
    frames_dir: Path | str,
    *,
    search_every: int = SEARCH_EVERY,
    min_score: float = MINIMUM_KEYPOINT_CONFIDENCE,
    min_points: int = MINIMUM_HAND_POINTS,
    model=None,
) -> np.ndarray:
    """Extract [N, 4] float32 normalized hand boxes from a directory of frame_*.jpg files."""
    paths = sorted(Path(frames_dir).glob("frame_*.jpg"))
    return extract_boxes_from_paths(
        paths,
        search_every=search_every,
        min_score=min_score,
        min_points=min_points,
        model=model,
    )


def process(task: tuple[str, str, str], *, model=None) -> tuple[str, int, int]:
    """Directory task compatible with ml/extract_hand_boxes.process()."""
    video_id, frames_dir, output = task
    paths = sorted(Path(frames_dir).glob("frame_*.jpg"))
    boxes = extract_boxes_from_paths(paths, search_every=SEARCH_EVERY, model=model)
    temporary = Path(output).with_suffix(".tmp.npy")
    np.save(temporary, boxes)
    temporary.replace(output)
    return video_id, int(np.isfinite(boxes[:, 0]).sum()), len(paths[::SEARCH_EVERY])
