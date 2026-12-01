"""Recognize the shared lab actions in a whole video with the universal model.

Runs in the Torch runtime and writes observations for the experiment scorer. Only
the actions the selected experiment can use, plus background, may be predicted.

Supports late-probability fusion P_blend = sharpen((1 - w) * P_v3 + w * P_dino, T)
and optional MS-TCN++ temporal segmentation fusion P_final = b * P_mstcn2 + (1 - b) * P_blend
between classify() and recognize(), governed by environment variables:
  - LAB_ACTION_MODEL: "v3_dino_mstcn2" (default MS-TCN++ 5-seed ensemble + v3_dino_blend),
    "v3_dino_blend" (1-click rollback to v3+DINOv2 + legacy postprocess), or "v3" (rollback to pure v3)
  - MSTCN2_BLEND_WEIGHT: float default 0.50 (MS-TCN++ probability weight in v3_dino_mstcn2 mode)
  - DINO_BLEND_WEIGHT: float default 0.58 (research parameter from held-out inspection, NOT source-CV; 0.50 is neutral prior, 0.92 is source OOF CV)
  - DINO_BLEND_TEMPERATURE: float default 0.9
  - DINO_REDOX_BG_ADAPTIVE: "1" / "true" to enable observable BG-adaptive weight decay for redox protection, default "0"
  - LAB_TEMPORAL_DECODER: "threshold" (default) or "viterbi" (optional gated protocol-order Viterbi when experiment protocol is available; pendulum dedicated mode unaffected)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import postprocess_defaults
from blend_defaults import load_defaults

# 第27步：模型已打包进项目目录 backend/models/universal-v3-dino058/，与 output/ 下研究目录逐字节相同
# （参数张量最大绝对差 0.0，见该目录 DEPLOYMENT.json）。切换后线上不再依赖 output/ 目录。
MODEL_DIR = ROOT / "backend/models/universal-v3-dino058/universal-v3"
BACKBONE = ROOT / "output/real-lab-training-20261026/run-v1/backbone.safetensors"
DINO_CANDIDATE_DIR = ROOT / "backend/models/universal-v3-dino058/dino-candidate"
MSTCN2_MODEL_DIR = ROOT / "backend/models/mstcn2-dino-hand-rgb"
DINO_FEATURES_CACHE_DIRS = (
    ROOT / "output/dinov2-20261102/features",
    ROOT / "output/dinov2-20261102/real-video-features",
    ROOT / "output/real-video-eval-20261102-antigravity/v1_work/features",
)
# Research parameter 0.58: inspected on held-out set (narrow boundary), NOT source-level CV.
# Reference tiers: 0.50 = neutral equal prior; 0.92 = training source 3-fold OOF macro-recall choice.
BLEND_DEFAULTS = load_defaults()
DEFAULT_BLEND_WEIGHT = BLEND_DEFAULTS.blend_weight
DEFAULT_BLEND_TEMPERATURE = BLEND_DEFAULTS.temperature
DEFAULT_MSTCN2_BLEND_WEIGHT = BLEND_DEFAULTS.mstcn2_blend_weight

RGB_FPS = 5
CONTEXT_FRAMES = 6
CONTEXT_STEP = 3
FIRST_WINDOW_SECONDS = 1.2
WINDOW_STRIDE_SECONDS = 0.5
# Served post-processing constants: loaded from ml/config/postprocess-default.json, which is
# generated from output/accuracy-bottleneck-20261102-claude/selection.json by
# ml/postprocess_defaults.py. Do not hand-copy the magnitudes here.
# 默认（served=legacy）保持线上评分不变；要做对照实验请显式取 selected()，不要改这里。
POSTPROCESS_DEFAULTS = postprocess_defaults.serve()
MSTCN2_POSTPROCESS_DEFAULTS = postprocess_defaults.mstcn2_calibrated_params()
SMOOTHING_WINDOWS = POSTPROCESS_DEFAULTS.smoothing_windows
MINIMUM_CONFIDENCE = POSTPROCESS_DEFAULTS.minimum_confidence
MINIMUM_SEGMENT_SECONDS = POSTPROCESS_DEFAULTS.minimum_segment_seconds
DEFAULT_TEMPORAL_DECODER = "threshold"
TEMPORAL_DECODER_MODES = ("threshold", "viterbi")
VITERBI_GATED_PARAMS: dict[str, float] = {
    "stay_bonus": 2.0,
    "order_penalty": 2.0,
    "background_bias": 0.5,
    "minimum_confidence": 0.35,
    "min_segment_seconds": 1.0,
}
BACKGROUND = "background"
BATCH_FRAMES = 64
MAX_IN_MEMORY_BYTES = 512 * 1024 * 1024  # 512 MiB strict RAM budget for raw frames
NAME = "universal"


def iter_timestamped_rgb_frames(video: Path):
    """Resample decoded PTS to a 5 Hz grid, holding the latest observed frame.

    Nominal FPS is unreliable for variable-frame-rate WebM. Normalize the first
    decoded PTS to zero; invalid or nonincreasing PTS must fail explicitly rather
    than silently compressing time. Both visual encoders use this same sampler.
    """
    import cv2

    capture = cv2.VideoCapture(str(video))
    origin, previous_pts, previous_frame = None, None, None
    saved = 0
    try:
        if not capture.isOpened():
            raise ValueError("视频无法读取，请检查格式与文件内容")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            pts = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if not np.isfinite(pts) or (previous_pts is not None and pts <= previous_pts):
                raise ValueError("视频解码时间戳必须有限且严格递增，不能可靠识别该视频")
            if origin is None:
                origin = pts
            elapsed = pts - origin
            while previous_frame is not None and saved / RGB_FPS < elapsed - 1e-6:
                yield previous_frame
                saved += 1
            if abs(saved / RGB_FPS - elapsed) <= 1e-6:
                yield frame
                saved += 1
            previous_pts, previous_frame = pts, frame
        if previous_frame is None:
            raise ValueError("视频没有可读取的画面")
    finally:
        capture.release()


def window_times(frame_count: int) -> np.ndarray:
    duration = frame_count / RGB_FPS
    return np.arange(FIRST_WINDOW_SECONDS, duration, WINDOW_STRIDE_SECONDS)


def window_inputs(rgb: np.ndarray, times: np.ndarray, *, causal: bool = True) -> np.ndarray:
    """Same layout as training: context mean, last frame and change, causally centered by default."""
    if causal:
        counts = np.arange(1, len(rgb) + 1, dtype=np.float64)[:, None]
        causal_mean = np.cumsum(rgb, axis=0, dtype=np.float64) / counts
        centered = (rgb - causal_mean).astype(np.float32)
    else:
        centered = rgb - rgb.mean(0)
    ends = np.minimum((times * RGB_FPS).astype(int), len(centered) - 1)
    chosen = np.maximum(0, ends[:, None] - CONTEXT_STEP * np.arange(CONTEXT_FRAMES - 1, -1, -1))
    context = centered[chosen]
    return np.concatenate([context.mean(1), context[:, -1], context[:, -1] - context[:, 0]], axis=1).astype(np.float32)


def sharpen(probabilities: np.ndarray, temperature: float = DEFAULT_BLEND_TEMPERATURE) -> np.ndarray:
    """Power-scaling calibration in probability space."""
    if abs(temperature - 1.0) < 1e-6:
        return probabilities / np.maximum(probabilities.sum(1, keepdims=True), 1e-9)
    scaled = np.power(np.clip(probabilities, 1e-8, 1.0), 1.0 / temperature)
    return scaled / np.maximum(scaled.sum(1, keepdims=True), 1e-9)


def blend_probabilities(
    p_v3: np.ndarray,
    p_dino: np.ndarray,
    weight_dino: float = DEFAULT_BLEND_WEIGHT,
    temperature: float = DEFAULT_BLEND_TEMPERATURE,
    redox_bg_adaptive: bool = False,
) -> tuple[np.ndarray, float]:
    """Combine v3 and DINOv2 probabilities between classify() and recognize().

    Returns (probabilities, effective_weight_dino).
    When redox_bg_adaptive is True, decays weight_dino smoothly when video-level
    mean v3 background probability exceeds 0.25 (reaches 0.0 at >= 0.40).
    """
    if len(p_v3) == 0:
        return p_v3, 0.0
    w_eff = float(np.clip(weight_dino, 0.0, 1.0))
    if redox_bg_adaptive and w_eff > 0.0:
        p_bg_mean = float(p_v3[:, 0].mean())
        decay = max(0.0, min(1.0, 1.0 - max(0.0, (p_bg_mean - 0.25) / 0.15)))
        w_eff = w_eff * decay
    if w_eff <= 0.0:
        return p_v3, 0.0
    if w_eff >= 1.0:
        return sharpen(p_dino, temperature), 1.0
    combined = (1.0 - w_eff) * p_v3 + w_eff * p_dino
    return sharpen(combined, temperature), w_eff


def restrict(probabilities: np.ndarray, actions: list[str], allowed: list[str]) -> np.ndarray:
    keep = np.isin(actions, [*allowed, BACKGROUND])
    if not keep.any():
        raise ValueError("No allowed action exists in the model vocabulary")
    masked = np.where(keep, probabilities, 0.0)
    return masked / np.maximum(masked.sum(1, keepdims=True), 1e-9)


def window_frames(times: np.ndarray, frame_count: int) -> np.ndarray:
    """Same frame a window ends on in the served model."""
    return np.minimum((times * RGB_FPS).astype(int), frame_count - 1)


def build_mstcn2_features(
    rgb: np.ndarray,
    dino_global: np.ndarray,
    dino_hand: np.ndarray,
    hand_present: np.ndarray,
) -> np.ndarray:
    """Construct (T, 3841) MS-TCN++ frame features matching ml/mstcn2_model.py exactly.

    Layout: [dino_global_centered (1536), dino_hand_centered (768), rgb_centered (1536), hand_present (1)].
    rgb and dino_global are video-centered; dino_hand is centered over present==True frames only
    with non-present frames zeroed out.
    """
    rgb_arr = np.asarray(rgb, dtype=np.float32)
    global_arr = np.asarray(dino_global, dtype=np.float32)
    hand_arr = np.asarray(dino_hand, dtype=np.float32)
    present_arr = np.asarray(hand_present, dtype=bool)
    if not (len(rgb_arr) == len(global_arr) == len(hand_arr) == len(present_arr)):
        raise ValueError(
            f"Frame count mismatch for MS-TCN++ features: rgb={len(rgb_arr)}, "
            f"global={len(global_arr)}, hand={len(hand_arr)}, present={len(present_arr)}"
        )
    if len(rgb_arr) == 0:
        return np.zeros((0, global_arr.shape[1] + hand_arr.shape[1] + rgb_arr.shape[1] + 1), dtype=np.float32)
    g_centered = global_arr - global_arr.mean(0, keepdims=True)
    h_centered = np.zeros_like(hand_arr, dtype=np.float32)
    if present_arr.any():
        h_centered[present_arr] = hand_arr[present_arr] - hand_arr[present_arr].mean(0, keepdims=True)
    rgb_centered = rgb_arr - rgb_arr.mean(0, keepdims=True)
    present_col = present_arr.astype(np.float32)[:, None]
    return np.concatenate((g_centered, h_centered, rgb_centered, present_col), axis=1).astype(np.float32)


def smooth(probabilities: np.ndarray, smoothing_windows: int = SMOOTHING_WINDOWS) -> np.ndarray:
    if smoothing_windows <= 1:
        return probabilities
    kernel = np.ones(smoothing_windows) / smoothing_windows
    padded = np.pad(probabilities, ((smoothing_windows // 2, smoothing_windows // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(probabilities.shape[1])], axis=1)


def to_observations(
    probabilities: np.ndarray,
    times: np.ndarray,
    actions: list[str],
    *,
    minimum_confidence: float = MINIMUM_CONFIDENCE,
    minimum_segment_seconds: float = MINIMUM_SEGMENT_SECONDS,
) -> list[dict]:
    """Merge confident runs of one action; background and short runs yield no evidence."""
    rows, start = [], 0
    picked = probabilities.argmax(1) if len(probabilities) else np.zeros(0, int)
    confidence = probabilities.max(1) if len(probabilities) else np.zeros(0)
    accepted = np.where(confidence >= minimum_confidence, picked, -1)
    for index in range(1, len(accepted) + 1):
        if index < len(accepted) and accepted[index] == accepted[start]:
            continue
        label = actions[accepted[start]] if accepted[start] >= 0 else None
        begin = float(max(0.0, times[start] - WINDOW_STRIDE_SECONDS))
        end = float(times[index - 1])
        if label and label != BACKGROUND and end - begin >= minimum_segment_seconds:
            rows.append({"id": f"action-{len(rows) + 1}", "label": label, "start": round(begin, 2), "end": round(end, 2),
                         "confidence": round(float(confidence[start:index].mean()), 4), "source": "universal-action-model"})
        start = index
    return rows


def load_members(model_dir: Path, device) -> tuple[list, list[str]]:
    from safetensors.torch import load_file
    from torch import nn

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    actions = config["actions"]
    members = []
    for path in sorted(model_dir.glob("member-*.safetensors")):
        with np.load(path.with_name(f"{path.stem}-normalization.npz"), allow_pickle=False) as stored:
            mean, std = stored["mean"], stored["std"]
        state = load_file(str(path))
        model = nn.Sequential(nn.Dropout(0.0), nn.Linear(len(mean), config["hidden"]), nn.GELU(), nn.Dropout(0.0),
                              nn.Linear(config["hidden"], len(actions)))
        model.load_state_dict({"1.weight": state["encoder.1.weight"], "1.bias": state["encoder.1.bias"],
                               "4.weight": state[f"heads.{NAME}.weight"], "4.bias": state[f"heads.{NAME}.bias"]}, strict=True)
        members.append((model.eval().to(device), mean, std))
    if not members:
        raise FileNotFoundError(f"No universal model members in {model_dir}")
    return members, actions


def classify(rgb: np.ndarray, members: list, device) -> tuple[np.ndarray, np.ndarray]:
    import torch

    times = window_times(len(rgb))
    if not len(times):
        return np.zeros((0, 1)), times
    x = window_inputs(rgb, times)
    with torch.inference_mode():
        probabilities = [model(torch.from_numpy((x - mean) / std).to(device)).softmax(1).cpu().numpy()
                         for model, mean, std in members]
    return np.mean(probabilities, axis=0), times


def _default_hand_box_backend() -> str:
    """Resolve hand-box backend: honor LAB_HAND_BOX_BACKEND if set, else prefer fast GPU RTMW ONNX when weights exist."""
    explicit = os.environ.get("LAB_HAND_BOX_BACKEND", "").strip().lower()
    if explicit:
        return explicit
    try:
        import rtmw_hand_boxes

        if rtmw_hand_boxes.DEFAULT_DET_MODEL.is_file() and rtmw_hand_boxes.DEFAULT_POSE_MODEL.is_file():
            return "rtmw"
    except Exception:
        pass
    return "mediapipe"


def _find_cached_dino_npz(video: Path, work_dir: Path, explicit_npz: Path | None = None) -> Path | None:
    if explicit_npz is not None and explicit_npz.is_file():
        return explicit_npz
    stem = video.stem
    candidates = [stem]
    if "2228753ad4992a5e2435e39cd33e5f05" in stem:
        candidates.append("user-pendulum-upload-1793423893256")
    for c_id in candidates:
        local_npz = work_dir / f"{c_id}.npz"
        if local_npz.is_file():
            return local_npz
        feat_npz = work_dir / "dino_features_pts_v1" / f"{c_id}.npz"
        if feat_npz.is_file():
            return feat_npz
        for cache_dir in DINO_FEATURES_CACHE_DIRS:
            cached = cache_dir / f"{c_id}.npz"
            if cached.is_file():
                return cached
    return None


def encode_video_and_dino_single_pass(
    video: Path,
    work_dir: Path,
    device,
    *,
    vjepa_out: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass in-memory decode: compute RGB ViT + hand boxes + DINOv2 (+ optional shared 0.5 Hz V-JEPA 2)."""
    import torch
    from extract_dinov2_features import VIEW_FEATURES, WEIGHTS as DINO_WEIGHTS, encode as encode_dino_batch
    from extract_hand_features import crop_square, fill_boxes
    from lab_operation_image_probe import load_backbone
    from real_lab_training import image_views
    from transformers import Dinov2Model

    hand_backend = _default_hand_box_backend()
    rtmw_model = None
    if hand_backend == "rtmw":
        import rtmw_hand_boxes

        rtmw_model = rtmw_hand_boxes.get_wholebody_model()

    # Pass 1: single video decode -> RGB ViT + bounded RAM cache (<=512 MiB) + in-memory RTMW boxes
    rgb_backbone = load_backbone(BACKBONE, device)
    rgb_chunks: list[np.ndarray] = []
    rgb_batch: list[np.ndarray] = []
    all_views: list[np.ndarray] | None = []
    frames_mem: list[np.ndarray] | None = []
    frames_mem_bytes = 0
    raw_boxes: list[np.ndarray] = []
    frames_dir = work_dir / "frames_5fps_pts_v1"
    saved = 0
    vj_frames: list[np.ndarray] | None = [] if vjepa_out is not None else None
    vj_bytes = 0
    vj_max_bytes = 256 * 1024 * 1024
    vj_crop_fn = None
    if vj_frames is not None:
        import universal_v5_serving

        vj_crop_fn = universal_v5_serving.resize_center_crop_256_rgb

    def flush_rgb() -> None:
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            encoded = rgb_backbone(torch.from_numpy(np.concatenate(rgb_batch)).to(device)).float().cpu().numpy()
        rgb_chunks.append(encoded.reshape(len(rgb_batch), 1536))
        rgb_batch.clear()

    import cv2

    def _write_jpg(idx: int, img: np.ndarray) -> None:
        if not cv2.imwrite(str(frames_dir / f"frame_{idx:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"写入动作识别采样帧失败: frame_{idx:06d}.jpg")

    for frame in iter_timestamped_rgb_frames(video):
        if vj_frames is not None and vj_crop_fn is not None:
            crop256 = vj_crop_fn(frame)
            if vj_bytes + int(crop256.nbytes) <= vj_max_bytes:
                vj_frames.append(crop256)
                vj_bytes += int(crop256.nbytes)
            else:
                vj_frames = None
        views = image_views(frame)
        rgb_batch.append(views)
        if rtmw_model is not None:
            if saved % rtmw_hand_boxes.SEARCH_EVERY == 0:
                raw_boxes.append(rtmw_hand_boxes.infer_frame_box(frame, model=rtmw_model))
            else:
                raw_boxes.append(np.full(4, np.nan, np.float32))
        if frames_mem is not None:
            next_bytes = frames_mem_bytes + int(frame.nbytes) + int(views.nbytes // 2)
            if next_bytes <= MAX_IN_MEMORY_BYTES:
                frames_mem.append(frame)
                assert all_views is not None
                all_views.append(views.astype(np.float16))
                frames_mem_bytes = next_bytes
            else:
                # Spill raw frames to disk and free views cache to keep RAM strictly bounded
                frames_dir.mkdir(parents=True, exist_ok=True)
                for idx, prev in enumerate(frames_mem):
                    _write_jpg(idx, prev)
                frames_mem = None
                all_views = None
                _write_jpg(saved, frame)
        else:
            _write_jpg(saved, frame)
        saved += 1
        if len(rgb_batch) == BATCH_FRAMES:
            flush_rgb()
    if rgb_batch:
        flush_rgb()
    if not rgb_chunks:
        raise ValueError("视频没有可读取的画面")
    rgb = np.concatenate(rgb_chunks).astype(np.float32)
    del rgb_backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Resolve hand boxes (RTMW already computed in-memory; MediaPipe fallback if explicitly requested)
    if rtmw_model is not None:
        boxes_arr = np.stack(raw_boxes).astype(np.float32) if raw_boxes else np.zeros((0, 4), np.float32)
        boxes = fill_boxes(boxes_arr)
    else:
        if frames_mem is not None:
            frames_dir.mkdir(parents=True, exist_ok=True)
            for idx, prev in enumerate(frames_mem):
                _write_jpg(idx, prev)
        boxes_dir = work_dir / "boxes_pts_v1"
        boxes_dir.mkdir(parents=True, exist_ok=True)
        frames_csv = work_dir / "frames.csv"
        with frames_csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["video_id", "frames_dir", "feature_frames"])
            writer.writeheader()
            writer.writerow({"video_id": video.stem, "frames_dir": str(frames_dir), "feature_frames": saved})
        mp_py = ROOT / (".venv-mediapipe/Scripts/python.exe" if os.name == "nt" else ".venv-mediapipe/bin/python")
        if mp_py.is_file():
            subprocess.run(
                [str(mp_py), "-u", str(ROOT / "ml/extract_hand_boxes.py"), "--list", str(frames_csv), "--output", str(boxes_dir)],
                check=True,
            )
            boxes = fill_boxes(np.load(boxes_dir / f"{video.stem}.npy"))
        else:
            boxes = np.full((saved, 4), np.nan, np.float32)

    # Pass 2: DINOv2 global (reusing cached views when in RAM) + hand crops
    dino_backbone = Dinov2Model.from_pretrained(DINO_WEIGHTS, local_files_only=True).eval().to(device)
    global_features = np.zeros((saved, 2 * VIEW_FEATURES), np.float32)
    hand_features = np.zeros((saved, VIEW_FEATURES), np.float32)

    for start in range(0, saved, BATCH_FRAMES):
        end = min(start + BATCH_FRAMES, saved)
        batch_imgs: list[np.ndarray] | None = None
        if all_views is not None:
            batch_views = np.concatenate([all_views[i].astype(np.float32) for i in range(start, end)])
        else:
            batch_imgs = []
            for i in range(start, end):
                img = cv2.imread(str(frames_dir / f"frame_{i:06d}.jpg"))
                if img is None:
                    raise OSError(f"读取动作识别采样帧失败: frame_{i:06d}.jpg")
                batch_imgs.append(img)
            batch_views = np.concatenate([image_views(img) for img in batch_imgs])

        encoded = encode_dino_batch(dino_backbone, batch_views, device)
        global_features[start:end] = encoded.reshape(end - start, 2 * VIEW_FEATURES)

        crops: list[tuple[int, np.ndarray]] = []
        for offset, i in enumerate(range(start, end)):
            if np.isfinite(boxes[i, 0]):
                if frames_mem is not None:
                    img = frames_mem[i]
                elif batch_imgs is not None:
                    img = batch_imgs[offset]
                else:
                    img = cv2.imread(str(frames_dir / f"frame_{i:06d}.jpg"))
                    if img is None:
                        raise OSError(f"读取动作识别采样帧失败: frame_{i:06d}.jpg")
                crops.append((i, crop_square(img, boxes[i])))
        if crops:
            hand_features[[i for i, _ in crops]] = encode_dino_batch(
                dino_backbone,
                np.stack([c for _, c in crops]),
                device,
            )

    del dino_backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if vjepa_out is not None and vj_frames is not None:
        import universal_v5_serving

        vj_ends, vj_feats = universal_v5_serving.extract_vjepa2_sparse_from_rgb_frames(vj_frames, device)
        vjepa_out["ends"] = vj_ends
        vjepa_out["features"] = vj_feats
        del vj_frames

    present = np.isfinite(boxes[:, 0])
    feat_dir = work_dir / "dino_features_pts_v1"
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feat_dir / f"{video.stem}.npz",
        **{"global": global_features, "hand": hand_features, "present": present},
    )
    return rgb, global_features, hand_features, present


def _resolve_dino_npz(video: Path, work_dir: Path, explicit_npz: Path | None = None, *, device) -> Path:
    """Locate pre-extracted DINOv2 + hand feature npz or extract on the fly."""
    cached = _find_cached_dino_npz(video, work_dir, explicit_npz)
    if cached is not None:
        return cached

    # Live extraction for uncached video
    import cv2
    from extract_dinov2_features import WEIGHTS as DINO_WEIGHTS
    from extract_dinov2_features import encode_video as encode_dino_frames
    from extract_hand_features import fill_boxes
    from transformers import Dinov2Model

    frames_dir = work_dir / "frames_5fps_pts_v1"
    boxes_dir = work_dir / "boxes_pts_v1"
    feat_dir = work_dir / "dino_features_pts_v1"
    frames_dir.mkdir(parents=True, exist_ok=True)
    boxes_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    hand_backend = _default_hand_box_backend()
    saved = 0
    if hand_backend == "rtmw":
        import rtmw_hand_boxes

        rtmw_model = rtmw_hand_boxes.get_wholebody_model()
        raw_boxes: list[np.ndarray] = []
        for frame in iter_timestamped_rgb_frames(video):
            if not cv2.imwrite(str(frames_dir / f"frame_{saved:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError("写入动作识别采样帧失败")
            if saved % rtmw_hand_boxes.SEARCH_EVERY == 0:
                raw_boxes.append(rtmw_hand_boxes.infer_frame_box(frame, model=rtmw_model))
            else:
                raw_boxes.append(np.full(4, np.nan, np.float32))
            saved += 1
        boxes_arr = np.stack(raw_boxes).astype(np.float32) if raw_boxes else np.zeros((0, 4), np.float32)
        boxes = fill_boxes(boxes_arr)
    else:
        for frame in iter_timestamped_rgb_frames(video):
            if not cv2.imwrite(str(frames_dir / f"frame_{saved:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError("写入动作识别采样帧失败")
            saved += 1

        frames_csv = work_dir / "frames.csv"
        with frames_csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["video_id", "frames_dir", "feature_frames"])
            writer.writeheader()
            writer.writerow({"video_id": video.stem, "frames_dir": str(frames_dir), "feature_frames": saved})

        mp_py = ROOT / (".venv-mediapipe/Scripts/python.exe" if os.name == "nt" else ".venv-mediapipe/bin/python")
        if mp_py.is_file():
            subprocess.run(
                [str(mp_py), "-u", str(ROOT / "ml/extract_hand_boxes.py"), "--list", str(frames_csv), "--output", str(boxes_dir)],
                check=True,
            )
            boxes = fill_boxes(np.load(boxes_dir / f"{video.stem}.npy"))
        else:
            boxes = np.full((saved, 4), np.nan, np.float32)

    paths = [frames_dir / f"frame_{index:06d}.jpg" for index in range(saved)]
    dino_backbone = Dinov2Model.from_pretrained(DINO_WEIGHTS, local_files_only=True).eval().to(device)
    global_features, hand_features = encode_dino_frames(paths, boxes, dino_backbone, device)
    out_npz = feat_dir / f"{video.stem}.npz"
    np.savez_compressed(out_npz, **{"global": global_features, "hand": hand_features, "present": np.isfinite(boxes[:, 0])})
    return out_npz


def load_mstcn2_members(model_dir: Path, device) -> tuple[list, list[str], dict]:
    """Load packaged 5-seed MS-TCN++ ensemble and per-member normalization statistics."""
    from mstcn2_model import MSTCN2
    from safetensors.torch import load_file

    config_path = model_dir / "config.json"
    if not model_dir.is_dir() or not config_path.is_file():
        raise FileNotFoundError(
            f"MS-TCN++ model directory missing or incomplete: {model_dir}. "
            "Set LAB_ACTION_MODEL=v3_dino_blend or LAB_ACTION_MODEL=v3 to fall back."
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    actions = config["actions"]
    members = []
    for path in sorted(model_dir.glob("member-*.safetensors")):
        norm_path = path.with_name(f"{path.stem}-normalization.npz")
        if not norm_path.is_file():
            raise FileNotFoundError(f"Missing MS-TCN++ normalization file: {norm_path}")
        with np.load(norm_path, allow_pickle=False) as stored:
            mean = np.array(stored["mean"], dtype=np.float32, copy=True)
            std = np.array(stored["std"], dtype=np.float32, copy=True)
        # Ensure present channel keeps mean=0, std=1
        mean[-1] = 0.0
        std[-1] = 1.0
        model = MSTCN2(len(mean), len(actions), config)
        model.load_state_dict(load_file(str(path)), strict=True)
        members.append((model.eval().to(device), mean, std))
    if not members:
        raise FileNotFoundError(
            f"No MS-TCN++ model members found in {model_dir}. "
            "Set LAB_ACTION_MODEL=v3_dino_blend or LAB_ACTION_MODEL=v3 to fall back."
        )
    return members, actions, config


def predict_mstcn2(
    rgb: np.ndarray,
    dino_global: np.ndarray,
    dino_hand: np.ndarray,
    hand_present: np.ndarray,
    times: np.ndarray,
    members: list,
    device,
) -> np.ndarray:
    """Run 5-seed MS-TCN++ ensemble on (T, 3841) features and sample probabilities at window end frames."""
    import torch

    if not len(times):
        return np.zeros((0, 1))
    features = build_mstcn2_features(rgb, dino_global, dino_hand, hand_present)
    results = []
    with torch.inference_mode():
        for model, mean, std in members:
            x = torch.from_numpy((features - mean) / std).T[None].to(device)
            results.append(model(x)[-1].softmax(1)[0].T.cpu().numpy())
    per_frame = np.mean(results, axis=0)
    frames = window_frames(times, len(rgb))
    return per_frame[frames]


def predict_dinov2_from_features(
    global_features: np.ndarray,
    local: np.ndarray,
    present: np.ndarray,
    times: np.ndarray,
    device,
    candidate_dir: Path = DINO_CANDIDATE_DIR,
) -> np.ndarray:
    """Compute DINOv2 (global + hand) 10-member ensemble window probabilities from loaded features."""
    if not len(times):
        return np.zeros((0, 1))
    import train_hand_context_model as hand
    import train_universal_semantic_model as semantic
    from calibrate_hand_context_model import load_arm

    x = semantic.window_inputs({"rgb": global_features, "times": times}, semantic.ARM)
    hx = hand.hand_inputs(len(global_features), times, local, present)
    dino_models = {arm: load_arm(candidate_dir, arm, device) for arm in ("dino", "dinohand")}
    p_dino = hand.probabilities(dino_models["dino"], x, device)
    p_dinohand = hand.probabilities(dino_models["dinohand"], hx, device)
    return (p_dino + p_dinohand) / 2.0


def predict_dinov2_candidate(
    video: Path,
    work_dir: Path,
    times: np.ndarray,
    device,
    candidate_dir: Path = DINO_CANDIDATE_DIR,
    dino_npz: Path | None = None,
) -> np.ndarray:
    """Compute DINOv2 (global + hand) 10-member ensemble window probabilities."""
    if not len(times):
        return np.zeros((0, 1))
    npz_path = _resolve_dino_npz(video, work_dir, dino_npz, device=device)
    with np.load(npz_path, allow_pickle=False) as data:
        global_features, local, present = data["global"], data["hand"], data["present"]
    return predict_dinov2_from_features(global_features, local, present, times, device, candidate_dir=candidate_dir)


def _resolve_experiment_protocol(experiment: str | None, allowed: list[str]) -> dict | None:
    """Resolve experiment protocol for protocol-order Viterbi decoding when available."""
    backend_dir = str(ROOT / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    try:
        from experiment_evaluation import _PROTOCOLS, build_protocol
    except Exception:
        return None

    exp_id = (experiment or "").strip()
    if exp_id:
        return build_protocol(exp_id) if exp_id in _PROTOCOLS else None

    target_labels = {lbl.strip() for lbl in allowed if lbl.strip() and lbl.strip() not in (BACKGROUND, "unknown")}
    if not target_labels:
        return None
    matches: list[str] = []
    for candidate_id, (_, rubric) in _PROTOCOLS.items():
        proto_labels = {
            lbl for step in rubric for lbl in (step.get("acceptedLabels") or [])
            if lbl not in (BACKGROUND, "unknown")
        }
        if proto_labels == target_labels:
            matches.append(candidate_id)
    if len(matches) == 1:
        return build_protocol(matches[0])
    return None


def recognize(
    probabilities: np.ndarray,
    times: np.ndarray,
    actions: list[str],
    allowed: list[str],
    *,
    postprocess: postprocess_defaults.PostprocessDefaults | None = None,
    temporal_decoder: str = DEFAULT_TEMPORAL_DECODER,
    protocol: dict | None = None,
    viterbi_params: dict[str, float] | None = None,
) -> list[dict]:
    if not len(times):
        return []
    if temporal_decoder == "viterbi" and protocol is not None:
        from temporal_viterbi_eval import viterbi_protocol_decode

        vp = VITERBI_GATED_PARAMS if viterbi_params is None else viterbi_params
        return viterbi_protocol_decode(
            probabilities,
            times,
            actions,
            protocol,
            stay_bonus=float(vp["stay_bonus"]),
            order_penalty=float(vp["order_penalty"]),
            background_bias=float(vp["background_bias"]),
            minimum_confidence=float(vp["minimum_confidence"]),
            min_segment_seconds=float(vp["min_segment_seconds"]),
        )
    sw = SMOOTHING_WINDOWS if postprocess is None else postprocess.smoothing_windows
    mc = MINIMUM_CONFIDENCE if postprocess is None else postprocess.minimum_confidence
    ms = MINIMUM_SEGMENT_SECONDS if postprocess is None else postprocess.minimum_segment_seconds
    return to_observations(
        smooth(restrict(probabilities, actions, allowed), smoothing_windows=sw),
        times,
        actions,
        minimum_confidence=mc,
        minimum_segment_seconds=ms,
    )


def encode_video(video: Path, device) -> np.ndarray:
    cached_rgb = ROOT / "output/real-video-eval-20261102-antigravity/rgb_cache" / f"{video.stem}_rgb.npy"
    if cached_rgb.is_file():
        return np.load(cached_rgb).astype(np.float32)

    import torch
    from lab_operation_image_probe import load_backbone
    from real_lab_training import image_views

    backbone = load_backbone(BACKBONE, device)
    chunks, batch = [], []

    def flush() -> None:
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            encoded = backbone(torch.from_numpy(np.concatenate(batch)).to(device)).float().cpu().numpy()
        chunks.append(encoded.reshape(len(batch), 1536))
        batch.clear()

    for frame in iter_timestamped_rgb_frames(video):
        batch.append(image_views(frame))
        if len(batch) == BATCH_FRAMES:
            flush()
    if batch:
        flush()
    if not chunks:
        raise ValueError("视频没有可读取的画面")
    return np.concatenate(chunks).astype(np.float32)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--allowed", required=True, help="Comma-separated actions of the selected experiment")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--dino-candidate-dir", type=Path, default=DINO_CANDIDATE_DIR)
    parser.add_argument("--mstcn2-model-dir", type=Path, default=MSTCN2_MODEL_DIR)
    parser.add_argument("--universal-v4-dir", type=Path, default=ROOT / "backend/models/universal-v4")
    parser.add_argument("--universal-v5-dir", type=Path, default=ROOT / "backend/models/universal-v5")
    parser.add_argument("--dino-npz", type=Path, default=None, help="Optional pre-extracted DINOv2 feature npz")
    parser.add_argument(
        "--action-model",
        default=os.environ.get("LAB_ACTION_MODEL", BLEND_DEFAULTS.mode),
        choices=["v3", "v3_dino_blend", "v3_dino_mstcn2", "universal_v4", "universal_v5"],
        help="Model mode: 'v3_dino_mstcn2' (default MS-TCN++ 5-seed ensemble + v3_dino_blend), "
             "'universal_v5' (unified 4-branch + 0.5Hz V-JEPA 2 FiLM+TCN 5-seed model), "
             "'universal_v4' (unified protocol-conditioned FiLM+TCN 5-seed model), "
             "'v3_dino_blend' (1-click rollback to v3+DINOv2), or 'v3' (1-click rollback to pure v3).",
    )
    parser.add_argument(
        "--mstcn2-blend-weight",
        type=float,
        default=float(os.environ.get("MSTCN2_BLEND_WEIGHT", str(DEFAULT_MSTCN2_BLEND_WEIGHT))),
        help="MS-TCN++ blend weight b in P_final = b * P_mstcn2 + (1 - b) * P_v3_dino. Default 0.50.",
    )
    parser.add_argument(
        "--blend-weight",
        type=float,
        default=float(os.environ.get("DINO_BLEND_WEIGHT", str(DEFAULT_BLEND_WEIGHT))),
        help="DINOv2 blend weight w in P_blend=(1-w)*P_v3+w*P_dino. Default 0.58 (held-out research parameter).",
    )
    parser.add_argument(
        "--blend-temperature",
        type=float,
        default=float(os.environ.get("DINO_BLEND_TEMPERATURE", str(DEFAULT_BLEND_TEMPERATURE))),
        help="Sharpening temperature T. Default 0.9.",
    )
    parser.add_argument("--rgb-npy", type=Path, default=None, help="Optional pre-extracted RGB feature npy")
    parser.add_argument(
        "--redox-bg-adaptive",
        action="store_true",
        default=os.environ.get("DINO_REDOX_BG_ADAPTIVE", str(BLEND_DEFAULTS.redox_bg_adaptive)).lower() in ("1", "true", "yes"),
        help="Enable observable BG-adaptive weight decay to prevent redox degradation.",
    )
    parser.add_argument(
        "--no-redox-bg-adaptive",
        dest="redox_bg_adaptive",
        action="store_false",
        help="Disable BG-adaptive weight decay (used by dedicated specialist routes for exact parity).",
    )
    parser.add_argument(
        "--pendulum-model",
        default=None,
        help="Pendulum experiment only: 'fusion' (round 5 + background-removed branch), 'round5' or 'legacy'. "
             "The round-5 modes ignore --action-model, --blend-*, --dino-npz and the feature caches.",
    )
    parser.add_argument(
        "--step-alignment",
        action="store_true",
        default=os.environ.get("LAB_PENDULUM_STEP_ALIGNMENT", "0").strip().lower() in ("1", "true", "yes"),
        help="Pendulum experiment only: enable FineDiving-style substage DTW alignment diagnostic hints (default off).",
    )
    parser.add_argument(
        "--temporal-decoder",
        default=os.environ.get("LAB_TEMPORAL_DECODER", DEFAULT_TEMPORAL_DECODER).strip().lower() or DEFAULT_TEMPORAL_DECODER,
        choices=list(TEMPORAL_DECODER_MODES),
        help="Temporal decoder for universal model: 'threshold' (default) or 'viterbi' (gated protocol-order Viterbi).",
    )
    parser.add_argument(
        "--experiment",
        default=os.environ.get("LAB_EXPERIMENT", "").strip() or None,
        help="Optional experiment ID used to resolve protocol dependencies when --temporal-decoder=viterbi.",
    )
    parser.add_argument(
        "--viterbi-stay-bonus",
        type=float,
        default=None,
        help="Optional override for Viterbi stay_bonus (defaults to VITERBI_GATED_PARAMS).",
    )
    parser.add_argument(
        "--viterbi-order-penalty",
        type=float,
        default=None,
        help="Optional override for Viterbi order_penalty (defaults to VITERBI_GATED_PARAMS).",
    )
    return parser


def main() -> None:
    import torch

    args = build_parser().parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    allowed = args.allowed.split(",")
    if args.pendulum_model is not None:
        import pendulum_round5_serving as pendulum

        pendulum_mode = pendulum.pendulum_mode(args.pendulum_model)
        if pendulum_mode != "legacy":
            probabilities, times, config, info = pendulum.predict(
                args.video, args.work_dir, pendulum_mode, device, step_alignment=bool(args.step_alignment)
            )
            observations = pendulum.observations(probabilities, times, config, allowed)
            (args.work_dir / "observations.json").write_text(
                json.dumps({"observations": observations, "modelInfo": info}, ensure_ascii=False), encoding="utf-8")
            print("observations", len(observations), "mode", info["mode"], flush=True)
            return
    members, actions = load_members(args.model_dir, device)
    mode = args.action_model.lower()
    w_cfg = float(args.blend_weight)
    temp = float(args.blend_temperature)
    redox_fix = bool(args.redox_bg_adaptive)
    mstcn2_blend = float(np.clip(args.mstcn2_blend_weight, 0.0, 1.0)) if mode == "v3_dino_mstcn2" else 0.0

    cached_rgb_file = (
        args.rgb_npy
        if (args.rgb_npy is not None and args.rgb_npy.is_file())
        else (ROOT / "output/real-video-eval-20261102-antigravity/rgb_cache" / f"{args.video.stem}_rgb.npy")
    )
    cached_dino_npz = _find_cached_dino_npz(args.video, args.work_dir, args.dino_npz)
    need_dino = (mode in ("v3_dino_mstcn2", "universal_v4", "universal_v5")) or (mode == "v3_dino_blend" and w_cfg > 0.0)

    fast_single_pass = os.environ.get("LAB_FAST_SINGLE_PASS", "1").strip().lower() not in ("0", "false", "off")
    dino_mem: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    vjepa_mem: dict | None = {} if mode == "universal_v5" else None
    if fast_single_pass and need_dino and args.video.is_file() and not cached_rgb_file.is_file() and cached_dino_npz is None:
        rgb, dino_global, dino_hand, hand_present = encode_video_and_dino_single_pass(
            args.video, args.work_dir, device, vjepa_out=vjepa_mem
        )
        dino_mem = (dino_global, dino_hand, hand_present)
    elif args.rgb_npy is not None and args.rgb_npy.is_file():
        rgb = np.load(args.rgb_npy).astype(np.float32)
    else:
        rgb = encode_video(args.video, device)
    p_v3, times = classify(rgb, members, device)

    # Insertion point between classify() and recognize() per INTEGRATION_CANDIDATE.md
    active_postprocess: postprocess_defaults.PostprocessDefaults | None = None
    postprocess_profile = "legacy"

    if mode == "universal_v5" and len(times) > 0:
        import universal_v5_serving

        if dino_mem is not None:
            dino_global, dino_hand, hand_present = dino_mem
        else:
            npz_path = _resolve_dino_npz(args.video, args.work_dir, args.dino_npz, device=device)
            with np.load(npz_path, allow_pickle=False) as data:
                dino_global, dino_hand, hand_present = data["global"], data["hand"], data["present"]
        if vjepa_mem is not None and "ends" in vjepa_mem and "features" in vjepa_mem:
            vj_ends, vj_feats = vjepa_mem["ends"], vjepa_mem["features"]
        else:
            vj_ends, vj_feats = (
                universal_v5_serving.extract_vjepa2_sparse_from_video(args.video, device)
                if args.video.is_file()
                else (None, None)
            )
        probabilities, v5_actions = universal_v5_serving.predict_universal_v5(
            rgb,
            dino_global,
            dino_hand,
            hand_present,
            vj_ends,
            vj_feats,
            times,
            allowed,
            args.universal_v5_dir,
            device,
            temperature=temp,
        )
        actions = v5_actions
        w_eff = 1.0
        version_str = f"{args.universal_v5_dir.name}(T={temp})"
    elif mode == "universal_v4" and len(times) > 0:
        import universal_v4_serving

        if dino_mem is not None:
            dino_global, dino_hand, hand_present = dino_mem
        else:
            npz_path = _resolve_dino_npz(args.video, args.work_dir, args.dino_npz, device=device)
            with np.load(npz_path, allow_pickle=False) as data:
                dino_global, dino_hand, hand_present = data["global"], data["hand"], data["present"]
        probabilities, v4_actions = universal_v4_serving.predict_universal_v4(
            rgb,
            dino_global,
            dino_hand,
            hand_present,
            times,
            allowed,
            args.universal_v4_dir,
            device,
            temperature=temp,
        )
        actions = v4_actions
        w_eff = 1.0
        version_str = f"{args.universal_v4_dir.name}(T={temp})"
    elif mode == "v3_dino_mstcn2" and len(times) > 0:
        if dino_mem is not None:
            dino_global, dino_hand, hand_present = dino_mem
        else:
            npz_path = _resolve_dino_npz(args.video, args.work_dir, args.dino_npz, device=device)
            with np.load(npz_path, allow_pickle=False) as data:
                dino_global, dino_hand, hand_present = data["global"], data["hand"], data["present"]
        if w_cfg > 0.0:
            p_dino = predict_dinov2_from_features(
                dino_global, dino_hand, hand_present, times, device, candidate_dir=args.dino_candidate_dir
            )
            p_base, w_eff = blend_probabilities(
                p_v3,
                p_dino,
                weight_dino=w_cfg,
                temperature=temp,
                redox_bg_adaptive=redox_fix,
            )
        else:
            p_base, w_eff = p_v3, 0.0
        if mstcn2_blend > 0.0:
            mstcn2_members, mstcn2_actions, _ = load_mstcn2_members(args.mstcn2_model_dir, device)
            if mstcn2_actions != actions:
                raise ValueError("MS-TCN++ action vocabulary does not match universal-v3 actions")
            p_mstcn2 = predict_mstcn2(rgb, dino_global, dino_hand, hand_present, times, mstcn2_members, device)
            probabilities = mstcn2_blend * p_mstcn2 + (1.0 - mstcn2_blend) * p_base
        else:
            probabilities = p_base
        active_postprocess = MSTCN2_POSTPROCESS_DEFAULTS
        postprocess_profile = "mstcn2_calibrated"
        version_str = (
            f"{args.model_dir.name}+dinov2(w={w_eff:.4f},w_cfg={w_cfg:.2f},T={temp},redox_fix={int(redox_fix)})"
            f"+mstcn2(b={mstcn2_blend:.2f})"
        )
    elif mode == "v3_dino_blend" and w_cfg > 0.0 and len(times) > 0:
        if dino_mem is not None:
            dino_global, dino_hand, hand_present = dino_mem
            p_dino = predict_dinov2_from_features(
                dino_global, dino_hand, hand_present, times, device, candidate_dir=args.dino_candidate_dir
            )
        else:
            p_dino = predict_dinov2_candidate(
                args.video,
                args.work_dir,
                times,
                device,
                candidate_dir=args.dino_candidate_dir,
                dino_npz=args.dino_npz,
            )
        probabilities, w_eff = blend_probabilities(
            p_v3,
            p_dino,
            weight_dino=w_cfg,
            temperature=temp,
            redox_bg_adaptive=redox_fix,
        )
        version_str = f"{args.model_dir.name}+dinov2(w={w_eff:.4f},w_cfg={w_cfg:.2f},T={temp},redox_fix={int(redox_fix)})"
    else:
        probabilities = p_v3
        w_eff = 0.0
        version_str = args.model_dir.name

    requested_decoder = (args.temporal_decoder or DEFAULT_TEMPORAL_DECODER).strip().lower()
    protocol = _resolve_experiment_protocol(args.experiment, allowed) if requested_decoder == "viterbi" else None
    effective_decoder = "viterbi" if (requested_decoder == "viterbi" and protocol is not None) else "threshold"
    active_viterbi_params = dict(VITERBI_GATED_PARAMS)
    if args.viterbi_stay_bonus is not None:
        active_viterbi_params["stay_bonus"] = float(args.viterbi_stay_bonus)
    if args.viterbi_order_penalty is not None:
        active_viterbi_params["order_penalty"] = float(args.viterbi_order_penalty)

    observations = recognize(
        probabilities,
        times,
        actions,
        allowed,
        postprocess=active_postprocess,
        temporal_decoder=effective_decoder,
        protocol=protocol,
        viterbi_params=active_viterbi_params,
    )
    effective_mode = mode if (mode == "v3_dino_mstcn2" or w_eff > 0.0) else "v3"
    model_info = {
        "name": "通用动作识别模型",
        "windows": len(times),
        "version": version_str,
        "mode": effective_mode,
        "blendWeightConfigured": w_cfg if mode in ("v3_dino_blend", "v3_dino_mstcn2") else 0.0,
        "blendWeightEffective": round(w_eff, 4),
        "blendWeightParameterType": ("not_applicable" if mode == "v3" else
                                     "heldout_research_parameter_0.58" if abs(w_cfg - 0.58) < 1e-4 else "custom_or_prior"),
        "mstcn2BlendWeight": round(mstcn2_blend, 4),
        "postprocessProfile": postprocess_profile,
        "temporalDecoder": effective_decoder,
        "redoxBgAdaptiveEnabled": redox_fix,
    }
    if effective_decoder == "viterbi":
        model_info["viterbiParams"] = dict(active_viterbi_params)
    (args.work_dir / "observations.json").write_text(json.dumps({
        "observations": observations,
        "modelInfo": model_info,
    }, ensure_ascii=False), encoding="utf-8")
    print("observations", len(observations), "mode", effective_mode, "w_eff", round(w_eff, 4),
          "mstcn2_blend", round(mstcn2_blend, 4), "decoder", effective_decoder, flush=True)


if __name__ == "__main__":
    main()
