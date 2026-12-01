"""Serve the round-5 pendulum refit, alone or fused with its background-removed twin.

Modes (``--pendulum-model`` / ``LAB_PENDULUM_MODEL``):
  fusion  p = 0.75 * round5(original frames) + 0.25 * round5-masked(background-removed frames)   [default]
  round5  p = round5(original frames)
  legacy  the universal v3 + DINOv2 blend (handled by predict_universal_video, not here)

Each refit is the 3-arm blend used in training, (1 - w) * p_rgb + w * mean(p_dino, p_dinohand), averaged over the
3 packaged seed sets x 5 members; then sharpened with the packaged temperature and turned into evidence with the
packaged post-processing. Packaged config comes from each model directory's config.json; nothing is hand-copied.

Research: ml/fuse_round5_masked.py in the pendulum-dataset-accuracy worktree (report-fusion.json, alpha 0.25).
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import tempfile
from itertools import islice
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import predict_universal_video as served

ROOT = served.ROOT
ROUND5_DIR = ROOT / "backend/models/pendulum-round5"
MASKED_DIR = ROOT / "backend/models/pendulum-round5-masked"
SETS = ("set1", "set2", "set3")
ARMS = ("rgb", "dino", "dinohand")
MODES = ("fusion", "round5", "legacy")
DEFAULT_MODE = "fusion"
FUSION_ALPHA = 0.25  # weight of the background-removed branch (report-fusion.json)

# Background removal, identical to mask_round5_background.py used to build the masked training frames.
SEG_WEIGHTS = MASKED_DIR / "yolov8s-seg.pt"
APPARATUS_WEIGHTS = ROOT / "backend/models/physics_detector_v3.pt"
KEEP_SEG = (0, 67)  # COCO person, cell phone
KEEP_APPARATUS = ("caliper", "ruler", "stopwatch")
MAX_BOX_AREA = 0.02
GREY = (124, 116, 104)
DILATE_FRACTION = 0.05
BOX_MARGIN = 0.03
SEG_CONF = 0.25
APPARATUS_CONF = 0.5
MASK_BATCH = 32
MASKED_JPEG_QUALITY = 92
# Frames as build_round5_real_pendulum.write_frames stored the real training videos: 480 px high, INTER_AREA, JPEG 92.
FRAME_HEIGHT = 480
FRAME_JPEG_QUALITY = 92
FRAMES_DIR = "frames_5fps_pendulum"
MASKED_FRAMES_DIR = "frames_5fps_pendulum_masked"
MEDIAPIPE_PYTHON = ROOT / (".venv-mediapipe/Scripts/python.exe" if os.name == "nt" else ".venv-mediapipe/bin/python")
HAND_BOX_TIMEOUT_SECONDS = 1800


@dataclass(frozen=True)
class RefitConfig:
    actions: list[str]
    blend_weight: float
    temperature: float
    smoothing_windows: int
    minimum_confidence: float
    minimum_segment_seconds: float


def pendulum_mode(value: str | None) -> str:
    mode = (value or "").strip().lower() or DEFAULT_MODE
    if mode not in MODES:
        raise ValueError(f"Unknown pendulum model {value!r}; expected one of {', '.join(MODES)}")
    return mode


def fuse(p_original: np.ndarray, p_masked: np.ndarray, alpha: float) -> np.ndarray:
    if p_original.shape != p_masked.shape:
        raise ValueError(f"Fusion branches are not aligned: {p_original.shape} vs {p_masked.shape}")
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"Fusion alpha must be in [0, 1], got {alpha}")
    return (1.0 - alpha) * p_original + alpha * p_masked


# ---------------------------------------------------------------- packaged models

def read_config(directory: Path) -> RefitConfig:
    payload = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    post = payload["postprocess"]
    if payload.get("kind") != "universal-refit" or list(payload.get("arms", [])) != list(ARMS):
        raise ValueError(f"{directory} is not a 3-arm universal refit")
    if post["fusion"] != 1.0:
        raise ValueError("Packaged postprocess mixes in online probabilities (fusion != 1.0); not supported")
    if post["weak_bias"]:
        raise ValueError("Packaged postprocess uses weak_bias; not supported")
    weight, temperature = float(payload["blendWeight"]), float(post["temperature"])
    if not (0.0 <= weight <= 1.0 and temperature > 0 and math.isfinite(temperature)):
        raise ValueError(f"Invalid blend weight or temperature in {directory}")
    return RefitConfig(actions=list(payload["actions"]), blend_weight=weight, temperature=temperature,
                       smoothing_windows=int(post["smoothing_windows"]),
                       minimum_confidence=float(post["minimum_confidence"]),
                       minimum_segment_seconds=float(post["minimum_segment_seconds"]))


def shared_config(directories: list[Path]) -> RefitConfig:
    configs = [read_config(d) for d in directories]
    if any(c != configs[0] for c in configs[1:]):
        raise ValueError(f"Packaged configs differ across {', '.join(str(d) for d in directories)}")
    return configs[0]


def set_dirs(root: Path) -> list[Path]:
    return [root / name for name in SETS]


def load_ensemble(root: Path, device) -> dict:
    from calibrate_hand_context_model import load_arm

    return {arm: [m for d in set_dirs(root) for m in load_arm(d, arm, device)] for arm in ARMS}


def refit_probabilities(ensemble: dict, rgb: np.ndarray, dino: Mapping[str, np.ndarray], times: np.ndarray, device,
                        blend_weight: float) -> np.ndarray:
    """Training-time blend (train_pendulum_round2.raw_refit) before sharpening."""
    import train_hand_context_model as hand
    import train_universal_semantic_model as semantic

    global_features, local, present = dino["global"], dino["hand"], np.asarray(dino["present"], bool)
    if not (len(global_features) == len(local) == len(present) == len(rgb)):
        raise ValueError("DINOv2 features are not aligned with RGB features")
    p_rgb = hand.probabilities(ensemble["rgb"], served.window_inputs(rgb, times), device)
    x_dino = semantic.window_inputs({"rgb": global_features, "times": times}, semantic.ARM)
    x_hand = hand.hand_inputs(len(rgb), times, local, present)
    p_dino = np.mean([hand.probabilities(ensemble["dino"], x_dino, device),
                      hand.probabilities(ensemble["dinohand"], x_hand, device)], axis=0)
    return (1.0 - blend_weight) * p_rgb + blend_weight * p_dino


@contextmanager
def _post_constants(config: RefitConfig) -> Iterator[None]:
    names = ("SMOOTHING_WINDOWS", "MINIMUM_CONFIDENCE", "MINIMUM_SEGMENT_SECONDS")
    saved = {name: getattr(served, name) for name in names}
    served.SMOOTHING_WINDOWS = config.smoothing_windows
    served.MINIMUM_CONFIDENCE = config.minimum_confidence
    served.MINIMUM_SEGMENT_SECONDS = config.minimum_segment_seconds
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(served, name, value)


def observations(probabilities: np.ndarray, times: np.ndarray, config: RefitConfig, allowed: list[str]) -> list[dict]:
    with _post_constants(config):
        return served.recognize(probabilities, times, config.actions, allowed)


# ---------------------------------------------------------------- frames like the training set

def training_size(height: int, width: int) -> tuple[int, int]:
    """(width, height) of a frame scaled to FRAME_HEIGHT, width rounded to even, as write_frames did."""
    return round(width * FRAME_HEIGHT / height / 2) * 2, FRAME_HEIGHT


def _fingerprint(video: Path) -> dict:
    stat = video.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "height": FRAME_HEIGHT, "quality": FRAME_JPEG_QUALITY}


def pendulum_frames(video: Path, work_dir: Path) -> list[Path]:
    """5 Hz frames (served PTS sampler) stored like the training frames; rebuilt unless they match this video."""
    import cv2

    target, marker = work_dir / FRAMES_DIR, work_dir / FRAMES_DIR / "frames.json"
    expected = _fingerprint(video)
    if marker.is_file():
        stored = json.loads(marker.read_text(encoding="utf-8"))
        paths = sorted(target.glob("frame_*.jpg"))
        if stored.get("video") == expected and stored.get("frames") == len(paths):
            return paths
    temporary = work_dir / f"{FRAMES_DIR}.partial"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    count = 0
    for frame in served.iter_timestamped_rgb_frames(video):
        image = cv2.resize(frame, training_size(*frame.shape[:2]), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(temporary / f"frame_{count:06d}.jpg"), image,
                           [cv2.IMWRITE_JPEG_QUALITY, FRAME_JPEG_QUALITY]):
            raise OSError("写入单摆模型采样帧失败")
        count += 1
    (temporary / "frames.json").write_text(json.dumps({"video": expected, "frames": count}), encoding="utf-8")
    shutil.rmtree(target, ignore_errors=True)
    temporary.replace(target)
    return sorted(target.glob("frame_*.jpg"))


def _resolve_pendulum_hand_backend() -> str:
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


def check_required_files(mode: str) -> None:
    """Fail before minutes of feature extraction if a packaged file is missing."""
    import extract_dinov2_features

    hand_backend = _resolve_pendulum_hand_backend()
    if hand_backend == "rtmw":
        import rtmw_hand_boxes

        hand_deps = [rtmw_hand_boxes.DEFAULT_DET_MODEL, rtmw_hand_boxes.DEFAULT_POSE_MODEL]
    else:
        hand_deps = [MEDIAPIPE_PYTHON]
    required = [served.BACKBONE, extract_dinov2_features.WEIGHTS, *hand_deps]
    roots = [ROUND5_DIR] + ([MASKED_DIR] if mode == "fusion" else [])
    for root in roots:
        for directory in set_dirs(root):
            required.append(directory / "config.json")
            required += [directory / f"{arm}-member-0.safetensors" for arm in ARMS]
    if mode == "fusion":
        required += [SEG_WEIGHTS, APPARATUS_WEIGHTS]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("单摆模型缺少文件（masked / round5 包或依赖）：" + "；".join(missing))


# ---------------------------------------------------------------- background removal

def keep_mask(image: np.ndarray, seg, apparatus, kernel: np.ndarray) -> np.ndarray:
    import cv2

    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    if seg.masks is not None:
        for polygon, cls in zip(seg.masks.xy, seg.boxes.cls.int().tolist(), strict=True):
            if cls in KEEP_SEG and len(polygon):
                cv2.fillPoly(mask, [np.asarray(polygon).astype(np.int32)], 255)
    mask = cv2.dilate(mask, kernel)
    for (x1, y1, x2, y2), cls in zip(apparatus.boxes.xyxy.tolist(), apparatus.boxes.cls.int().tolist(), strict=True):
        if apparatus.names[cls] in KEEP_APPARATUS and (x2 - x1) * (y2 - y1) <= MAX_BOX_AREA * w * h:
            mx, my = BOX_MARGIN * w, BOX_MARGIN * h
            mask[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)] = 255
    return mask


def grey_out(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full_like(image, GREY)
    out[mask > 0] = image[mask > 0]
    return out


def mask_frames(paths: list[Path], target: Path) -> list[Path]:
    import cv2
    import torch
    from ultralytics import YOLO

    for weights in (SEG_WEIGHTS, APPARATUS_WEIGHTS):
        if not weights.is_file():
            raise FileNotFoundError(f"缺少去背景模型权重：{weights}")
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    use_cuda = torch.cuda.is_available()
    seg_model, apparatus_model = YOLO(str(SEG_WEIGHTS)), YOLO(str(APPARATUS_WEIGHTS))
    written = []
    for start in range(0, len(paths), MASK_BATCH):
        batch = paths[start:start + MASK_BATCH]
        images = [cv2.imread(str(p)) for p in batch]
        if any(image is None for image in images):
            raise ValueError("去背景时读取采样帧失败")
        segs = seg_model.predict(images, conf=SEG_CONF, half=use_cuda, verbose=False)
        boxes = apparatus_model.predict(images, conf=APPARATUS_CONF, half=use_cuda, verbose=False)
        for path, image, seg, apparatus in zip(batch, images, segs, boxes, strict=True):
            size = max(3, int(DILATE_FRACTION * image.shape[0]) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            out_path = target / path.name
            if not cv2.imwrite(str(out_path), grey_out(image, keep_mask(image, seg, apparatus, kernel)),
                               [cv2.IMWRITE_JPEG_QUALITY, MASKED_JPEG_QUALITY]):
                raise OSError("写入去背景帧失败")
            written.append(out_path)
    return written


# ---------------------------------------------------------------- features of saved frames

def hand_boxes(paths: list[Path], work_dir: Path, video_id: str) -> np.ndarray:
    from extract_hand_features import fill_boxes

    hand_backend = _resolve_pendulum_hand_backend()
    if hand_backend == "rtmw":
        import rtmw_hand_boxes

        boxes = rtmw_hand_boxes.extract_boxes_from_paths(paths)
        if len(boxes) != len(paths):
            raise ValueError(f"手部框数量 {len(boxes)} 与帧数 {len(paths)} 不一致")
        return fill_boxes(boxes)

    if not MEDIAPIPE_PYTHON.is_file():
        raise FileNotFoundError(f"单摆模型需要 mediapipe 手部检测环境：{MEDIAPIPE_PYTHON}")
    listing, boxes_dir = work_dir / f"{video_id}-frames.csv", work_dir / f"{video_id}-boxes"
    shutil.rmtree(boxes_dir, ignore_errors=True)
    boxes_dir.mkdir(parents=True)
    with listing.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["video_id", "frames_dir", "feature_frames"])
        writer.writeheader()
        writer.writerow({"video_id": video_id, "frames_dir": str(paths[0].parent), "feature_frames": len(paths)})
    completed = subprocess.run([str(MEDIAPIPE_PYTHON), "-u", str(ROOT / "ml/extract_hand_boxes.py"), "--list",
                                str(listing), "--output", str(boxes_dir)], capture_output=True, text=True,
                               errors="replace", timeout=HAND_BOX_TIMEOUT_SECONDS)
    if completed.returncode:
        raise RuntimeError(f"手部检测失败：{(completed.stdout + completed.stderr)[-1500:]}")
    boxes = np.load(boxes_dir / f"{video_id}.npy")
    if len(boxes) != len(paths):
        raise ValueError(f"手部框数量 {len(boxes)} 与帧数 {len(paths)} 不一致")
    return fill_boxes(boxes)


def dino_features(paths: list[Path], boxes: np.ndarray, device) -> dict:
    from extract_dinov2_features import WEIGHTS, encode_video
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(WEIGHTS, local_files_only=True).eval().to(device)
    global_features, hand = encode_video(paths, boxes, model, device)
    return {"global": global_features, "hand": hand, "present": np.isfinite(boxes[:, 0])}


def frame_rgb_features(paths: list[Path], device) -> np.ndarray:
    """Backbone features of saved JPEG frames, as improve_pendulum_action_model.rgb_features computes them."""
    import cv2
    import torch
    from lab_operation_image_probe import load_backbone
    from real_lab_training import image_views

    def _load_views(path: Path) -> np.ndarray:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Unreadable frame {path}")
        return image_views(frame)

    backbone = load_backbone(served.BACKBONE, device)
    chunks = []
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(paths), served.BATCH_FRAMES):
            views = list(pool.map(_load_views, paths[start:start + served.BATCH_FRAMES]))
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                values = backbone(torch.from_numpy(np.concatenate(views)).to(device)).float().cpu().numpy()
            chunks.append(values.reshape(len(views), 1536))
    return np.concatenate(chunks).astype(np.float32)


# ---------------------------------------------------------------- whole video

def branch_probabilities(root: Path, frames: list[Path], work_dir: Path, video_id: str, times: np.ndarray, device,
                         blend_weight: float, return_dino: bool = False):
    dino = dino_features(frames, hand_boxes(frames, work_dir, video_id), device)
    probs = refit_probabilities(load_ensemble(root, device), frame_rgb_features(frames, device), dino, times, device,
                                blend_weight)
    return (probs, dino) if return_dino else probs


def _sample_frames(video):
    import cv2

    for frame in served.iter_timestamped_rgb_frames(video):
        yield cv2.resize(frame, training_size(*frame.shape[:2]), interpolation=cv2.INTER_AREA)


def _masked_images(images):
    import cv2
    import torch
    from ultralytics import YOLO

    seg_model, apparatus_model = YOLO(str(SEG_WEIGHTS)), YOLO(str(APPARATUS_WEIGHTS))
    options = {"half": torch.cuda.is_available(), "verbose": False}
    while batch := list(islice(images, MASK_BATCH)):
        segs = seg_model.predict(batch, conf=SEG_CONF, **options)
        boxes = apparatus_model.predict(batch, conf=APPARATUS_CONF, **options)
        for image, seg, apparatus in zip(batch, segs, boxes, strict=True):
            size = max(3, int(DILATE_FRACTION * image.shape[0]) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            yield grey_out(image, keep_mask(image, seg, apparatus, kernel))


class _FrameBuffer:
    """Sequential JPEG payloads preserve training pixels and spill to one temporary file."""

    def __init__(self, stream):
        self.stream = stream
        self.sizes = []

    def append(self, image, quality):
        import cv2

        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise OSError("Could not encode pendulum frame")
        self.stream.write(encoded)
        self.sizes.append(encoded.nbytes)

    def images(self, stride=1):
        import cv2

        self.stream.seek(0)
        for i, size in enumerate(self.sizes):
            if i % stride:
                self.stream.seek(size, os.SEEK_CUR)
                continue
            data = np.frombuffer(self.stream.read(size), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unreadable buffered frame {i}")
            yield image


def _buffer_boxes(buffer):
    import rtmw_hand_boxes as rtmw
    from extract_hand_features import fill_boxes

    boxes = np.full((len(buffer.sizes), 4), np.nan, np.float32)
    model = rtmw.get_wholebody_model()
    for i, image in enumerate(buffer.images(rtmw.SEARCH_EVERY)):
        boxes[i * rtmw.SEARCH_EVERY] = rtmw.infer_frame_box(image, model=model)
    return fill_boxes(boxes)


def _buffer_branch(buffer, boxes, root, rgb_model, dino_model, times, device, config):
    import torch
    from extract_dinov2_features import BATCH_FRAMES, VIEW_FEATURES, encode
    from extract_hand_features import crop_square
    from real_lab_training import image_views

    n = len(boxes)
    rgb = np.empty((n, 1536), np.float32)
    glob = np.empty((n, 2 * VIEW_FEATURES), np.float32)
    hand = np.zeros((n, VIEW_FEATURES), np.float32)
    present = np.isfinite(boxes[:, 0])
    frames = buffer.images()
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, n, BATCH_FRAMES):
            images = list(islice(frames, BATCH_FRAMES))
            end = start + len(images)
            views = np.concatenate(list(pool.map(image_views, images)))
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                values = rgb_model(torch.from_numpy(views).to(device)).float().cpu().numpy()
            rgb[start:end] = values.reshape(len(images), -1)
            glob[start:end] = encode(dino_model, views, device).reshape(len(images), -1)
            indices = np.flatnonzero(present[start:end]) + start
            if len(indices):
                crops = [crop_square(images[i - start], boxes[i]) for i in indices]
                hand[indices] = encode(dino_model, np.stack(crops), device)
    dino = {"global": glob, "hand": hand, "present": present}
    return refit_probabilities(load_ensemble(root, device), rgb, dino, times, device, config.blend_weight), dino


def _fast_prediction(video, work_dir, mode, device, config, reuse_boxes):
    from extract_dinov2_features import WEIGHTS
    from transformers import Dinov2Model
    from lab_operation_image_probe import load_backbone

    work_dir.mkdir(parents=True, exist_ok=True)
    # Two concurrent buffers share a 128 MiB encoded-frame budget. Views live for one batch.
    with ExitStack() as stack:
        def buffer():
            stream = stack.enter_context(tempfile.SpooledTemporaryFile(max_size=64 << 20, dir=work_dir))
            return _FrameBuffer(stream)

        raw = buffer()
        for frame in _sample_frames(video):
            raw.append(frame, FRAME_JPEG_QUALITY)
        times = served.window_times(len(raw.sizes))
        if not len(times):
            return np.zeros((0, len(config.actions))), times, None
        boxes = _buffer_boxes(raw)
        if mode == "fusion":
            masked = buffer()
            for image in _masked_images(raw.images()):
                masked.append(image, MASKED_JPEG_QUALITY)
            masked_boxes = boxes if reuse_boxes else _buffer_boxes(masked)
        rgb_model = load_backbone(served.BACKBONE, device)
        dino_model = Dinov2Model.from_pretrained(WEIGHTS, local_files_only=True).eval().to(device)
        p, dino = _buffer_branch(raw, boxes, ROUND5_DIR, rgb_model, dino_model, times, device, config)
        if mode == "fusion":
            pm, _ = _buffer_branch(masked, masked_boxes, MASKED_DIR, rgb_model, dino_model, times, device, config)
            p = fuse(p, pm, FUSION_ALPHA)
        return p, times, dino


def predict(video: Path, work_dir: Path, mode: str, device,
            step_alignment: bool = False) -> tuple[np.ndarray, np.ndarray, RefitConfig, dict]:
    """Sharpened window probabilities, their times, the packaged config and model info for one video.

    Every feature comes from frames stored like the real training videos; feature caches are never read.
    """
    if mode not in ("round5", "fusion"):
        raise ValueError(f"Mode {mode!r} is not served by the round-5 refit")
    check_required_files(mode)
    config = shared_config(set_dirs(ROUND5_DIR))
    if mode == "fusion" and shared_config(set_dirs(MASKED_DIR)) != config:
        raise ValueError("Round-5 and masked packaged configs differ")
    fast = os.getenv("LAB_FAST_PENDULUM", "1") == "1" and _resolve_pendulum_hand_backend() == "rtmw"
    reuse_boxes = mode == "fusion" and os.getenv("LAB_PENDULUM_REUSE_HAND_BOXES", "0") == "1"
    if fast:
        p, times, orig_dino = _fast_prediction(video, work_dir, mode, device, config, reuse_boxes)
    else:
        frames = pendulum_frames(video, work_dir)
        times = served.window_times(len(frames))
    info = {"name": "单摆专用动作识别模型", "windows": len(times), "mode": f"pendulum_{mode}",
            "version": f"pendulum-round5({'+'.join(SETS)})", "fusionAlpha": 0.0, "temperature": config.temperature,
            "blendWeight": config.blend_weight, "frameHeight": FRAME_HEIGHT,
            "postprocess": {"smoothingWindows": config.smoothing_windows,
                            "minimumConfidence": config.minimum_confidence,
                            "minimumSegmentSeconds": config.minimum_segment_seconds}}
    info.update(fastPendulum=fast, reusedMaskedHandBoxes=fast and reuse_boxes)
    if not len(times):
        return np.zeros((0, len(config.actions))), times, config, info
    if not fast:
        if step_alignment:
            p, orig_dino = branch_probabilities(ROUND5_DIR, frames, work_dir, "pendulum", times, device,
                                                config.blend_weight, return_dino=True)
        else:
            p = branch_probabilities(ROUND5_DIR, frames, work_dir, "pendulum", times, device, config.blend_weight)
            orig_dino = None
        if mode == "fusion":
            masked = mask_frames(frames, work_dir / MASKED_FRAMES_DIR)
            p_masked = branch_probabilities(MASKED_DIR, masked, work_dir, "pendulum-masked", times, device,
                                            config.blend_weight)
            p = fuse(p, p_masked, FUSION_ALPHA)
    if mode == "fusion":
        info.update(version=f"pendulum-round5({'+'.join(SETS)})+masked(alpha={FUSION_ALPHA})", fusionAlpha=FUSION_ALPHA)
    sharpened = served.sharpen(p, config.temperature)
    if step_alignment and orig_dino is not None:
        from step_quality_alignment import DEFAULT_EXEMPLAR_BANK, evaluate_pendulum_alignment

        if DEFAULT_EXEMPLAR_BANK.is_file():
            obs = observations(sharpened, times, config, list(config.actions))
            info["stepAlignment"] = evaluate_pendulum_alignment(orig_dino, obs, DEFAULT_EXEMPLAR_BANK)
    return sharpened, times, config, info
