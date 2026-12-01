"""Resumable preparation pipeline for the 12-video public-20261126-electricity batch.

Steps (all resumable / skip completed files):
  A (frames):         OpenCV PTS 5 FPS resampling -> datasets/public-20261126-electricity/<bv>/frames_5fps/
                      + datasets/public-20261126-electricity/frames.csv
  B (features):       Extract output/public-20261126-electricity/features/{boxes,rgb,dino}
                      - boxes/*.npy via .venv-mediapipe (matching existing real videos)
                      - rgb/*.npy   via .venv-vla GPU backbone (1536-d float32)
                      - dino/*.npz  via .venv-vla GPU DINOv2-base (global 1536, hand 768, present bool)
  C (proposals):      Load 400-sim joint model (heads + mstcn2 w035, blend=0.50 + gated Viterbi)
                      and generate per-video action proposals + UP-author-grouped dev/train split.
  D (contact_sheets): Render 6-column JPEG contact sheets with timestamps & pre-label overlays
                      to output/public-20261126-electricity/contact_sheets/<bv>.jpg.
  E (draft):          Write ml/annotations/electricity-public-20261126-draft.json (same schema as
                      electricity-public-20261123.json, plus dev/train split, proposals_with_conf,
                      and contact_sheet paths).

Strictly read-only with respect to backend/models/, ml/config/, and existing model weights.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

DEFAULT_DATASET_DIR = ROOT / "datasets/public-20261126-electricity"
DEFAULT_MANIFEST = DEFAULT_DATASET_DIR / "manifest.json"
DEFAULT_FRAMES_CSV = DEFAULT_DATASET_DIR / "frames.csv"
DEFAULT_OUTPUT_DIR = ROOT / "output/public-20261126-electricity"
DEFAULT_FEATURES_DIR = DEFAULT_OUTPUT_DIR / "features"
DEFAULT_CONTACT_SHEETS_DIR = DEFAULT_OUTPUT_DIR / "contact_sheets"
DEFAULT_PROPOSALS_DIR = DEFAULT_OUTPUT_DIR / "proposals"
DEFAULT_DRAFT_JSON = ROOT / "ml/annotations/electricity-public-20261126-draft.json"
DEFAULT_HEADS_DIR = ROOT / "output/electricity-b3d400-joint-strat65/heads"
DEFAULT_MSTCN2_DIR = ROOT / "output/electricity-b3d400-mstcn2-strat65/model-mstcn2-w035"
MEDIAPIPE_PYTHON = ROOT / (".venv-mediapipe/Scripts/python.exe" if os.name == "nt" else ".venv-mediapipe/bin/python")

RGB_FPS = 5.0
JOINT_BLEND = 0.50
SEEDS = 5
ALL_STEPS = ("A", "B", "C", "D", "E")

# Distinct BGR banner colors per label for quick visual review on contact sheets.
LABEL_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "background": (70, 70, 70),
    "wire_connect": (30, 145, 230),
    "adjust_instrument": (35, 175, 95),
    "read_instrument": (205, 130, 35),
    "handle_equipment": (185, 90, 175),
    "write_record": (55, 95, 215),
}


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_npy_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_manifest(manifest_path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    accepted: list[dict[str, Any]] = []
    rejected: dict[str, str] = {}
    for entry in raw.get("videos", []):
        status = str(entry.get("status", "")).strip().lower()
        vid = str(entry["id"])
        if status == "accepted":
            accepted.append(entry)
        else:
            rejected[vid] = str(entry.get("reject_reason") or "rejected_in_manifest")
    return accepted, rejected


# ---------------------------------------------------------------------------
# Step A: 5 FPS PTS-based frame extraction + frames.csv
# ---------------------------------------------------------------------------

def _frame_done_marker(frames_dir: Path) -> Path:
    return frames_dir / ".done.json"


def _is_frames_done(video_path: Path, frames_dir: Path) -> int | None:
    marker = _frame_done_marker(frames_dir)
    if not marker.is_file():
        return None
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
        stat = video_path.stat()
        count = int(info.get("feature_frames", 0))
        if (
            count > 0
            and info.get("source_size") == stat.st_size
            and (frames_dir / f"frame_{count - 1:06d}.jpg").is_file()
        ):
            return count
    except Exception:
        return None
    return None


def step_a_extract_frames(
    accepted: list[dict[str, Any]],
    dataset_dir: Path,
    frames_csv: Path,
    features_dir: Path,
    only: str | None = None,
) -> list[dict[str, Any]]:
    from predict_universal_video import iter_timestamped_rgb_frames

    rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(accepted, start=1):
        vid = str(entry["id"])
        video_path = dataset_dir / vid / "video.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video file: {video_path}")
        frames_dir = dataset_dir / vid / "frames_5fps"
        existing = _is_frames_done(video_path, frames_dir)
        if existing is not None:
            print(f"[Step A {idx:02d}/{len(accepted)}] SKIP {vid}: {existing} frames", flush=True)
            rows.append({"video_id": vid, "frames_dir": str(frames_dir.resolve()), "feature_frames": existing})
            continue
        if only and vid != only:
            continue

        t0 = time.monotonic()
        frames_dir.mkdir(parents=True, exist_ok=True)
        # Clean stale frame_*.jpg if a previous run was interrupted mid-video.
        for stale in frames_dir.glob("frame_*.jpg"):
            stale.unlink()

        saved = 0
        for frame in iter_timestamped_rgb_frames(video_path):
            out_jpg = frames_dir / f"frame_{saved:06d}.jpg"
            if not cv2.imwrite(str(out_jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Failed to write frame {out_jpg}")
            saved += 1

        if saved <= 0:
            raise ValueError(f"{vid}: extracted 0 frames from {video_path}")
        stat = video_path.stat()
        write_json_atomic(
            _frame_done_marker(frames_dir),
            {
                "video_id": vid,
                "feature_frames": saved,
                "fps": RGB_FPS,
                "source_size": stat.st_size,
                "source_mtime_ns": stat.st_mtime_ns,
            },
        )
        elapsed = time.monotonic() - t0
        print(
            f"[Step A {idx:02d}/{len(accepted)}] DONE {vid}: {saved} frames ({saved / RGB_FPS:.1f}s) in {elapsed:.1f}s",
            flush=True,
        )
        rows.append({"video_id": vid, "frames_dir": str(frames_dir.resolve()), "feature_frames": saved})

    if not only:
        _write_frames_csv(frames_csv, rows)
        _write_frames_csv(features_dir / "frames.csv", rows)
        print(f"[Step A] wrote {frames_csv} ({len(rows)} videos)", flush=True)
    return rows


def _write_frames_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["video_id", "frames_dir", "feature_frames"])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _load_frames_csv(frames_csv: Path) -> list[dict[str, Any]]:
    if not frames_csv.is_file():
        raise FileNotFoundError(f"Missing {frames_csv}; run Step A first.")
    with frames_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [
        {
            "video_id": row["video_id"],
            "frames_dir": row["frames_dir"],
            "feature_frames": int(row["feature_frames"]),
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Step B: Feature extraction (boxes via .venv-mediapipe, rgb & dino via GPU)
# ---------------------------------------------------------------------------

def _valid_npy(path: Path, expected_shape: tuple[int, ...], expected_dtype: np.dtype) -> bool:
    if not path.is_file():
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        return arr.shape == expected_shape and arr.dtype == expected_dtype
    except Exception:
        return False


def _valid_dino_npz(path: Path, expected_frames: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as stored:
            if set(stored.files) != {"global", "hand", "present"}:
                return False
            return (
                stored["global"].shape == (expected_frames, 1536)
                and stored["global"].dtype == np.float32
                and stored["hand"].shape == (expected_frames, 768)
                and stored["hand"].dtype == np.float32
                and stored["present"].shape == (expected_frames,)
                and stored["present"].dtype == np.bool_
            )
    except Exception:
        return False


def step_b_extract_features(
    frames_csv: Path,
    features_dir: Path,
    only: str | None = None,
) -> dict[str, dict[str, Any]]:
    import torch

    rows = _load_frames_csv(frames_csv)
    target_rows = [r for r in rows if not only or r["video_id"] == only]

    boxes_dir = features_dir / "boxes"
    rgb_dir = features_dir / "rgb"
    dino_dir = features_dir / "dino"
    boxes_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    # 1) Hand boxes via .venv-mediapipe (exact same pipeline as existing real videos)
    missing_boxes = [
        r for r in target_rows
        if not _valid_npy(boxes_dir / f"{r['video_id']}.npy", (r["feature_frames"], 4), np.dtype(np.float32))
    ]
    if missing_boxes:
        if not MEDIAPIPE_PYTHON.is_file():
            raise FileNotFoundError(f"Missing MediaPipe venv python: {MEDIAPIPE_PYTHON}")
        # Remove any corrupt/mismatched box files before invoking extract_hand_boxes.py
        for r in missing_boxes:
            p = boxes_dir / f"{r['video_id']}.npy"
            if p.exists():
                p.unlink()
        cmd = [
            str(MEDIAPIPE_PYTHON),
            "-u",
            str(ROOT / "ml/extract_hand_boxes.py"),
            "--list",
            str(frames_csv),
            "--output",
            str(boxes_dir),
            "--backend",
            "mediapipe",
        ]
        if only:
            cmd.extend(["--only", only])
        print(f"[Step B/boxes] running MediaPipe on {len(missing_boxes)} video(s)...", flush=True)
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        print(f"[Step B/boxes] done in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        print(f"[Step B/boxes] SKIP all {len(target_rows)} videos already have valid boxes/*.npy", flush=True)

    # 2) RGB ViT features (1536-d float32, matching improve_pendulum_action_model.rgb_features)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    missing_rgb = [
        r for r in target_rows
        if not _valid_npy(rgb_dir / f"{r['video_id']}.npy", (r["feature_frames"], 1536), np.dtype(np.float32))
    ]
    if missing_rgb:
        from lab_operation_image_probe import load_backbone
        from predict_universal_video import BACKBONE
        from real_lab_training import image_views

        print(f"[Step B/rgb] loading RGB backbone on {device} for {len(missing_rgb)} video(s)...", flush=True)
        backbone = load_backbone(BACKBONE, device)
        try:
            for idx, r in enumerate(missing_rgb, start=1):
                vid = r["video_id"]
                t0 = time.monotonic()
                paths = sorted(Path(r["frames_dir"]).glob("frame_*.jpg"))
                if len(paths) != r["feature_frames"]:
                    raise ValueError(f"{vid}: expected {r['feature_frames']} jpgs, found {len(paths)}")
                chunks: list[np.ndarray] = []
                for start in range(0, len(paths), 32):
                    views = []
                    for path in paths[start : start + 32]:
                        frame = cv2.imread(str(path))
                        if frame is None:
                            raise ValueError(f"Unreadable frame {path}")
                        views.append(image_views(frame))
                    batch = torch.from_numpy(np.concatenate(views)).to(device)
                    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                        encoded = backbone(batch).float().cpu().numpy()
                    chunks.append(encoded.reshape(len(views), 1536))
                features = np.concatenate(chunks).astype(np.float32)
                save_npy_atomic(rgb_dir / f"{vid}.npy", features)
                print(
                    f"[Step B/rgb {idx:02d}/{len(missing_rgb)}] DONE {vid}: {features.shape} in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        finally:
            del backbone
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        print(f"[Step B/rgb] SKIP all {len(target_rows)} videos already have valid rgb/*.npy", flush=True)

    # 3) DINOv2 global + hand features (matching extract_dinov2_features.py)
    missing_dino = [
        r for r in target_rows
        if not _valid_dino_npz(dino_dir / f"{r['video_id']}.npz", r["feature_frames"])
    ]
    if missing_dino:
        from extract_dinov2_features import WEIGHTS as DINO_WEIGHTS
        from extract_dinov2_features import encode_video as encode_dino_video
        from extract_hand_features import fill_boxes
        from transformers import Dinov2Model

        print(f"[Step B/dino] loading DINOv2-base on {device} for {len(missing_dino)} video(s)...", flush=True)
        model = Dinov2Model.from_pretrained(DINO_WEIGHTS, local_files_only=True).eval().to(device)
        try:
            for idx, r in enumerate(missing_dino, start=1):
                vid = r["video_id"]
                t0 = time.monotonic()
                paths = sorted(Path(r["frames_dir"]).glob("frame_*.jpg"))
                raw_boxes = np.load(boxes_dir / f"{vid}.npy")
                if len(raw_boxes) != len(paths):
                    raise ValueError(f"{vid}: boxes length {len(raw_boxes)} != frames {len(paths)}")
                filled = fill_boxes(raw_boxes)
                global_feat, hand_feat = encode_dino_video(paths, filled, model, device)
                present = np.isfinite(filled[:, 0]).astype(np.bool_)
                save_npz_atomic(
                    dino_dir / f"{vid}.npz",
                    **{"global": global_feat.astype(np.float32), "hand": hand_feat.astype(np.float32), "present": present},
                )
                print(
                    f"[Step B/dino {idx:02d}/{len(missing_dino)}] DONE {vid}: "
                    f"frames={len(paths)} present={present.mean():.1%} in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        print(f"[Step B/dino] SKIP all {len(target_rows)} videos already have valid dino/*.npz", flush=True)

    # Validate format & gather stats
    stats: dict[str, dict[str, Any]] = {}
    for r in target_rows:
        vid = r["video_id"]
        n = r["feature_frames"]
        if not _valid_npy(boxes_dir / f"{vid}.npy", (n, 4), np.dtype(np.float32)):
            raise ValueError(f"{vid}: invalid boxes/{vid}.npy")
        if not _valid_npy(rgb_dir / f"{vid}.npy", (n, 1536), np.dtype(np.float32)):
            raise ValueError(f"{vid}: invalid rgb/{vid}.npy")
        if not _valid_dino_npz(dino_dir / f"{vid}.npz", n):
            raise ValueError(f"{vid}: invalid dino/{vid}.npz")
        with np.load(dino_dir / f"{vid}.npz", allow_pickle=False) as stored:
            present_rate = float(stored["present"].mean()) if n > 0 else 0.0
        stats[vid] = {"feature_frames": n, "duration_s": round(n / RGB_FPS, 2), "present_rate": round(present_rate, 4)}
    return stats


# ---------------------------------------------------------------------------
# Step C: 400-sim joint model auto-prelabel proposals + UP-author dev/train split
# ---------------------------------------------------------------------------

def _observations_to_full_timeline(
    observations: list[dict[str, Any]],
    duration_s: float,
) -> list[list[Any]]:
    """Convert foreground observations into contiguous [start_s, end_s, label] segments covering [0, duration_s]."""
    timeline: list[list[Any]] = []
    cursor = 0.0
    for obs in sorted(observations, key=lambda o: (float(o["start"]), float(o["end"]))):
        s = max(cursor, min(float(obs["start"]), duration_s))
        e = max(s, min(float(obs["end"]), duration_s))
        if s - cursor >= 0.05:
            timeline.append([round(cursor, 2), round(s, 2), "background"])
        if e - s >= 0.05:
            timeline.append([round(s, 2), round(e, 2), str(obs["label"])])
            cursor = e
    if duration_s - cursor >= 0.05 or not timeline:
        timeline.append([round(cursor, 2), round(duration_s, 2), "background"])
    return timeline


def suggest_dev_train_split(
    accepted: list[dict[str, Any]],
    per_video_proposals: dict[str, dict[str, Any]],
    dev_count: int = 3,
) -> dict[str, Any]:
    """Select 2-3 videos from distinct single-video UP authors for dev, keeping all others in train.

    - Never touches Suite A/B (all 12 videos are brand new batch2 videos).
    - Keeps multi-video uploaders (e.g. 水浅浪深) wholly in train so dev has zero uploader overlap.
    - Prefers standard school electricity experiments with solid duration (>= 200s) and non-empty proposals.
    """
    uploader_counts: dict[str, int] = {}
    for entry in accepted:
        up = str(entry.get("uploader") or "")
        uploader_counts[up] = uploader_counts.get(up, 0) + 1

    # Exclude multi-video uploaders and compilation/novelty videos from dev anchor candidates.
    candidates: list[dict[str, Any]] = []
    for entry in accepted:
        vid = str(entry["id"])
        up = str(entry.get("uploader") or "")
        title = str(entry.get("title") or "")
        if uploader_counts.get(up, 0) > 1:
            continue
        if "趣味" in title or "7个" in title:
            continue
        prop = per_video_proposals.get(vid, {})
        seg_count = len(prop.get("proposals_with_conf", []))
        dur = float(prop.get("duration_s") or entry.get("duration_s") or 0.0)
        candidates.append(
            {
                "id": vid,
                "uploader": up,
                "title": title,
                "duration_s": dur,
                "seg_count": seg_count,
                "mean_conf": float(prop.get("mean_conf") or 0.0),
            }
        )

    # Bucket by experiment topic to maximize topic diversity in dev:
    # (1) lamp power/resistance, (2) Ohm's law / U-I-R, (3) series-parallel / rheostat
    def topic_of(title: str) -> str:
        if "电功率" in title or "小灯泡" in title:
            return "lamp_power_resistance"
        if "电流" in title or "电压" in title or "电阻" in title:
            return "ohm_law_uir"
        return "circuit_rheostat"

    chosen_dev: list[str] = []
    used_topics: set[str] = set()
    used_uploaders: set[str] = set()

    # Sort deterministically: prefer videos with proposals, moderate-to-high confidence, and ~240-360s duration.
    def rank_key(item: dict[str, Any]) -> tuple[int, float, float, str]:
        has_segs = 1 if item["seg_count"] >= 3 else 0
        dur_penalty = abs(item["duration_s"] - 300.0)
        return (-has_segs, -item["mean_conf"], dur_penalty, item["id"])

    ranked = sorted(candidates, key=rank_key)
    for item in ranked:
        if len(chosen_dev) >= dev_count:
            break
        topic = topic_of(item["title"])
        if topic in used_topics or item["uploader"] in used_uploaders:
            continue
        chosen_dev.append(item["id"])
        used_topics.add(topic)
        used_uploaders.add(item["uploader"])

    for item in ranked:
        if len(chosen_dev) >= dev_count:
            break
        if item["id"] not in chosen_dev and item["uploader"] not in used_uploaders:
            chosen_dev.append(item["id"])
            used_uploaders.add(item["uploader"])

    dev_set = set(chosen_dev)
    train_ids = [str(e["id"]) for e in accepted if str(e["id"]) not in dev_set]
    uploaders_map = {str(e["id"]): str(e.get("uploader") or "") for e in accepted}
    return {
        "dev": chosen_dev,
        "train": train_ids,
        "uploaders": uploaders_map,
        "rationale": (
            "Grouped strictly by UP author (zero uploader overlap between dev and train; "
            "multi-video uploader '水浅浪深' kept wholly in train; 3 distinct single-video uploaders "
            "covering diverse electricity experiment types reserved for dev, untouched Suite A/B)."
        ),
    }


def step_c_generate_proposals(
    accepted: list[dict[str, Any]],
    frames_csv: Path,
    features_dir: Path,
    proposals_dir: Path,
    heads_dir: Path,
    mstcn2_dir: Path,
    blend: float = JOINT_BLEND,
    only: str | None = None,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    import torch

    import eval_electricity_b3d100_joint as joint
    import predict_universal_video as served
    import run_electricity_b3d100_mstcn2 as mstcn
    import train_universal_electricity_round as round_data
    from experiment_evaluation import build_protocol
    from mstcn2_model import FrameFeatureStore

    rows = _load_frames_csv(frames_csv)
    target_rows = [r for r in rows if not only or r["video_id"] == only]
    proposals_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    todo_rows: list[dict[str, Any]] = []
    for r in target_rows:
        vid = r["video_id"]
        cache_path = proposals_dir / f"{vid}.json"
        if not force and cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("feature_frames") == r["feature_frames"]
                and cached.get("heads_dir") == str(heads_dir.resolve())
                and cached.get("mstcn2_dir") == str(mstcn2_dir.resolve())
            ):
                results[vid] = cached
                print(
                    f"[Step C] SKIP {vid}: {len(cached['proposals_with_conf'])} segs "
                    f"(mean_conf={cached['mean_conf']:.3f})",
                    flush=True,
                )
                continue
        todo_rows.append(r)

    if not todo_rows:
        return results

    # Verify readability of heads_dir & mstcn2_dir explicitly before loading.
    try:
        joint.check_head_files(heads_dir)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot read heads directory '{heads_dir}': {exc}. "
            f"Grant read permission to the current user (e.g. icacls \"{heads_dir}\" /grant \"%USERNAME%:(OI)(CI)RX\" /T) "
            f"or pass an accessible --heads-dir."
        ) from exc

    mstcn2_resolved = joint.resolve_mstcn2_dir(mstcn2_dir, 0.35)
    mstcn2_cfg = joint.load_mstcn2_config(mstcn2_resolved)

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Step C] loading 400-sim joint model on {device}: heads={heads_dir} mstcn2={mstcn2_resolved} blend={blend:.2f}",
        flush=True,
    )

    rgb_members, _ = round_data.load_members(heads_dir / "universal-v3", device)
    dino_members = {arm: round_data.load_arm(heads_dir / "dino-candidate", arm, device) for arm in ("dino", "dinohand")}

    rgb_dir = features_dir / "rgb"
    dino_dir = features_dir / "dino"

    videos: list[dict[str, Any]] = []
    for r in todo_rows:
        vid = r["video_id"]
        rgb = np.load(rgb_dir / f"{vid}.npy").astype(np.float32)
        times = served.window_times(len(rgb))
        with np.load(dino_dir / f"{vid}.npz", allow_pickle=False) as stored:
            present_rate = float(stored["present"].mean()) if len(stored["present"]) else 0.0
        videos.append(
            {
                "id": vid,
                "rgb": rgb,
                "times": times,
                "feature_frames": len(rgb),
                "duration_s": round(len(rgb) / RGB_FPS, 2),
                "present_rate": round(present_rate, 4),
            }
        )

    inputs = round_data.DinoInputs()
    inputs.add_many(videos, dino_dir)
    store = FrameFeatureStore(mstcn2_cfg["feature_set"], dino_dir)
    mstcn.register_videos_with_dino_dir(store, videos, dino_dir)

    heads_pred = round_data.make_before_predictors(rgb_members, dino_members, inputs, device)["before_deployed_blend"]
    tcn_pred = joint.make_tcn_predictor(mstcn2_resolved, mstcn2_cfg, store, device)
    viterbi_decode = joint.make_decoders()["viterbi"]
    protocol = build_protocol("electricity")
    allowed = joint.seg.allowed_for("electricity")

    for idx, video in enumerate(videos, start=1):
        vid = video["id"]
        t0 = time.monotonic()
        p_heads = heads_pred(video)
        p_tcn = tcn_pred(video)
        probs = blend * p_tcn + (1.0 - blend) * p_heads
        times = video["times"]
        observations, _states = viterbi_decode(probs, times, protocol, allowed)

        proposals_with_conf = [
            [
                round(float(obs["start"]), 2),
                round(float(obs["end"]), 2),
                str(obs["label"]),
                round(float(obs["confidence"]), 4),
            ]
            for obs in observations
        ]
        timeline = _observations_to_full_timeline(observations, video["duration_s"])
        mean_conf = (
            round(float(np.mean([p[3] for p in proposals_with_conf])), 4)
            if proposals_with_conf
            else 0.0
        )

        record = {
            "video_id": vid,
            "feature_frames": video["feature_frames"],
            "duration_s": video["duration_s"],
            "present_rate": video["present_rate"],
            "blend": blend,
            "heads_dir": str(heads_dir.resolve()),
            "mstcn2_dir": str(mstcn2_resolved.resolve()),
            "proposals_with_conf": proposals_with_conf,
            "segments": timeline,
            "segment_count": len(proposals_with_conf),
            "mean_conf": mean_conf,
        }
        write_json_atomic(proposals_dir / f"{vid}.json", record)
        results[vid] = record
        print(
            f"[Step C {idx:02d}/{len(videos)}] DONE {vid}: {len(proposals_with_conf)} segs "
            f"mean_conf={mean_conf:.3f} in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# Step D: Contact sheets (6-column grid, 6-8s interval, timestamp + pre-label)
# ---------------------------------------------------------------------------

def _choose_interval_seconds(duration_s: float, requested: float | None) -> float:
    if requested is not None and requested > 0:
        return float(requested)
    if duration_s <= 240.0:
        return 6.0
    if duration_s <= 350.0:
        return 7.0
    return 8.0


def _label_at_time(
    t_s: float,
    proposals_with_conf: list[list[Any]],
) -> tuple[str, float | None]:
    for start_s, end_s, label, conf in proposals_with_conf:
        if float(start_s) <= t_s <= float(end_s):
            return str(label), float(conf)
    return "background", None


def _fmt_mmss(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 60:02d}:{total % 60:02d} ({total}s)"


def step_d_generate_contact_sheets(
    accepted: list[dict[str, Any]],
    frames_csv: Path,
    proposals: dict[str, dict[str, Any]],
    contact_sheets_dir: Path,
    interval_s: float | None = None,
    columns: int = 6,
    tile_width: int = 320,
    tile_height: int = 216,
    only: str | None = None,
    force: bool = False,
) -> dict[str, str]:
    rows = {r["video_id"]: r for r in _load_frames_csv(frames_csv)}
    contact_sheets_dir.mkdir(parents=True, exist_ok=True)
    sheet_paths: dict[str, str] = {}

    for idx, entry in enumerate(accepted, start=1):
        vid = str(entry["id"])
        if only and vid != only:
            continue
        out_path = contact_sheets_dir / f"{vid}.jpg"
        rel_path = str(out_path.relative_to(ROOT)).replace("\\", "/")
        sheet_paths[vid] = rel_path

        if not force and out_path.is_file() and out_path.stat().st_size > 1024:
            print(f"[Step D {idx:02d}/{len(accepted)}] SKIP {vid}: {rel_path}", flush=True)
            continue

        row = rows[vid]
        frames_dir = Path(row["frames_dir"])
        n_frames = int(row["feature_frames"])
        duration_s = n_frames / RGB_FPS
        step_s = _choose_interval_seconds(duration_s, interval_s)
        step_frames = max(1, int(round(step_s * RGB_FPS)))

        prop = proposals.get(vid, {})
        proposals_with_conf = prop.get("proposals_with_conf", [])
        present_rate = float(prop.get("present_rate", 0.0))
        mean_conf = float(prop.get("mean_conf", 0.0))

        sample_indices = list(range(0, n_frames, step_frames))
        if n_frames > 0 and (not sample_indices or (n_frames - 1 - sample_indices[-1]) >= step_frames // 2):
            sample_indices.append(n_frames - 1)

        tiles: list[np.ndarray] = []
        banner_h = 38
        img_h = tile_height - banner_h
        for frame_idx in sample_indices:
            jpg = frames_dir / f"frame_{frame_idx:06d}.jpg"
            image = cv2.imread(str(jpg))
            if image is None:
                raise FileNotFoundError(f"Missing frame {jpg}")
            t_s = frame_idx / RGB_FPS
            label, conf = _label_at_time(t_s, proposals_with_conf)
            color = LABEL_COLORS_BGR.get(label, (90, 90, 90))

            scale = min(tile_width / image.shape[1], img_h / image.shape[0])
            resized = cv2.resize(
                image,
                (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
            tile = np.full((tile_height, tile_width, 3), 20, dtype=np.uint8)
            tile[:banner_h, :] = color
            x_off = (tile_width - resized.shape[1]) // 2
            y_off = banner_h + (img_h - resized.shape[0]) // 2
            tile[y_off : y_off + resized.shape[0], x_off : x_off + resized.shape[1]] = resized

            # Line 1: MM:SS (xxxs)
            cv2.putText(
                tile,
                _fmt_mmss(t_s),
                (6, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            # Line 2: pre-label + confidence
            label_text = f"{label} ({conf:.2f})" if conf is not None else "background"
            cv2.putText(
                tile,
                label_text,
                (6, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            # Subtle border
            cv2.rectangle(tile, (0, 0), (tile_width - 1, tile_height - 1), (45, 45, 45), 1)
            tiles.append(tile)

        rows_count = math.ceil(len(tiles) / columns)
        blank = np.full((tile_height, tile_width, 3), 20, dtype=np.uint8)
        tiles.extend(blank.copy() for _ in range(rows_count * columns - len(tiles)))
        grid = np.vstack(
            [np.hstack(tiles[r * columns : (r + 1) * columns]) for r in range(rows_count)]
        )

        # Header bar
        header_h = 40
        header = np.full((header_h, grid.shape[1], 3), 28, dtype=np.uint8)
        summary_text = (
            f"{vid} | dur={duration_s:.1f}s ({n_frames}f @5fps) | interval={step_s:.0f}s "
            f"| present={present_rate:.1%} | segs={len(proposals_with_conf)} | mean_conf={mean_conf:.2f}"
        )
        cv2.putText(
            header,
            summary_text,
            (12, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        sheet = np.vstack([header, grid])
        tmp_jpg = out_path.with_suffix(".tmp.jpg")
        if not cv2.imwrite(str(tmp_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"Failed to write contact sheet {tmp_jpg}")
        tmp_jpg.replace(out_path)
        print(
            f"[Step D {idx:02d}/{len(accepted)}] DONE {vid}: {len(sample_indices)} tiles -> {rel_path}",
            flush=True,
        )

    return sheet_paths


# ---------------------------------------------------------------------------
# Step E: Draft annotation JSON
# ---------------------------------------------------------------------------

def step_e_write_draft(
    accepted: list[dict[str, Any]],
    rejected: dict[str, str],
    proposals: dict[str, dict[str, Any]],
    sheet_paths: dict[str, str],
    draft_json: Path,
    heads_dir: Path,
    mstcn2_dir: Path,
    blend: float,
) -> dict[str, Any]:
    split = suggest_dev_train_split(accepted, proposals, dev_count=3)
    videos_field: dict[str, list[list[Any]]] = {}
    proposals_field: dict[str, list[list[Any]]] = {}
    video_meta: dict[str, dict[str, Any]] = {}

    for entry in accepted:
        vid = str(entry["id"])
        prop = proposals[vid]
        videos_field[vid] = prop["segments"]
        proposals_field[vid] = prop["proposals_with_conf"]
        video_meta[vid] = {
            "title": entry.get("title", ""),
            "uploader": entry.get("uploader", ""),
            "url": entry.get("url", ""),
            "duration_s": prop["duration_s"],
            "feature_frames": prop["feature_frames"],
            "present_rate": prop["present_rate"],
            "segment_count": prop["segment_count"],
            "mean_conf": prop["mean_conf"],
            "suggested_split": "dev" if vid in split["dev"] else "train",
            "contact_sheet": sheet_paths.get(vid, ""),
        }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "root": "datasets/public-20261126-electricity",
        "holdout": [],
        "suggested_split": split,
        "rejected": rejected,
        "model_provenance": {
            "heads_dir": str(heads_dir.resolve()),
            "mstcn2_dir": str(mstcn2_dir.resolve()),
            "blend": blend,
            "decoder": "viterbi_gated",
        },
        "videos": videos_field,
        "proposals_with_conf": proposals_field,
        "contact_sheets": sheet_paths,
        "video_meta": video_meta,
    }
    write_json_atomic(draft_json, payload)
    print(f"[Step E] wrote {draft_json} ({len(videos_field)} videos)", flush=True)
    return payload


def print_summary_table(
    accepted: list[dict[str, Any]],
    proposals: dict[str, dict[str, Any]],
    split: dict[str, Any] | None,
    sheet_paths: dict[str, str],
) -> None:
    dev_set = set(split["dev"]) if split else set()
    print(
        f"\n{'Video ID':14} {'Uploader':16} {'Frames':>7} {'Dur(s)':>7} {'Present':>8} "
        f"{'Segs':>5} {'Conf':>6} {'Split':>6} {'Contact Sheet'}",
        flush=True,
    )
    print("-" * 115, flush=True)
    for entry in accepted:
        vid = str(entry["id"])
        up = str(entry.get("uploader") or "")[:14]
        prop = proposals.get(vid, {})
        frames = prop.get("feature_frames", 0)
        dur = prop.get("duration_s", entry.get("duration_s", 0.0))
        present = prop.get("present_rate", 0.0)
        segs = prop.get("segment_count", 0)
        conf = prop.get("mean_conf", 0.0)
        sp = ("dev" if vid in dev_set else "train") if split else "-"
        sheet = sheet_paths.get(vid, "-")
        print(
            f"{vid:14} {up:16} {frames:7d} {dur:7.1f} {present:7.1%} "
            f"{segs:5d} {conf:6.3f} {sp:>6} {sheet}",
            flush=True,
        )


def parse_steps(raw: str) -> list[str]:
    tokens = [t.strip().upper() for t in raw.split(",") if t.strip()]
    invalid = [t for t in tokens if t not in ALL_STEPS]
    if invalid:
        raise ValueError(f"Unknown steps: {invalid}; valid steps are {ALL_STEPS}")
    return tokens


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--frames-csv", type=Path, default=DEFAULT_FRAMES_CSV)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--proposals-dir", type=Path, default=DEFAULT_PROPOSALS_DIR)
    parser.add_argument("--contact-sheets-dir", type=Path, default=DEFAULT_CONTACT_SHEETS_DIR)
    parser.add_argument("--draft-json", type=Path, default=DEFAULT_DRAFT_JSON)
    parser.add_argument("--heads-dir", type=Path, default=DEFAULT_HEADS_DIR)
    parser.add_argument("--mstcn2-dir", type=Path, default=DEFAULT_MSTCN2_DIR)
    parser.add_argument("--blend", type=float, default=JOINT_BLEND)
    parser.add_argument("--interval-s", type=float, default=None, help="Contact sheet thumbnail interval in seconds (default: adaptive 6-8s)")
    parser.add_argument("--columns", type=int, default=6)
    parser.add_argument("--steps", default="A,B,C,D,E", help="Comma-separated steps to run from A,B,C,D,E")
    parser.add_argument("--only", default=None, help="Process a single video ID")
    parser.add_argument("--force-proposals", action="store_true")
    parser.add_argument("--force-contact-sheets", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    steps = parse_steps(args.steps)
    accepted, rejected = load_manifest(args.manifest)
    print(f"[INIT] manifest={args.manifest} accepted={len(accepted)} rejected={len(rejected)} steps={steps}", flush=True)

    feature_stats: dict[str, dict[str, Any]] = {}
    proposals: dict[str, dict[str, Any]] = {}
    sheet_paths: dict[str, str] = {}
    split: dict[str, Any] | None = None

    if "A" in steps:
        step_a_extract_frames(accepted, args.dataset_dir, args.frames_csv, args.features_dir, only=args.only)

    if "B" in steps:
        feature_stats = step_b_extract_features(args.frames_csv, args.features_dir, only=args.only)

    if "C" in steps:
        proposals = step_c_generate_proposals(
            accepted,
            args.frames_csv,
            args.features_dir,
            args.proposals_dir,
            args.heads_dir,
            args.mstcn2_dir,
            blend=args.blend,
            only=args.only,
            force=args.force_proposals,
        )
    else:
        # Load cached proposals if available for downstream steps D/E
        for entry in accepted:
            vid = str(entry["id"])
            p = args.proposals_dir / f"{vid}.json"
            if p.is_file():
                proposals[vid] = json.loads(p.read_text(encoding="utf-8"))
            elif vid in feature_stats:
                proposals[vid] = {**feature_stats[vid], "proposals_with_conf": [], "segments": [], "segment_count": 0, "mean_conf": 0.0}

    if "D" in steps:
        sheet_paths = step_d_generate_contact_sheets(
            accepted,
            args.frames_csv,
            proposals,
            args.contact_sheets_dir,
            interval_s=args.interval_s,
            columns=args.columns,
            only=args.only,
            force=args.force_contact_sheets,
        )

    if "E" in steps:
        if args.only:
            print("[Step E] skipped when --only is set", flush=True)
        else:
            missing_props = [str(e["id"]) for e in accepted if str(e["id"]) not in proposals]
            if missing_props:
                raise RuntimeError(f"Cannot write draft JSON; missing proposals for: {missing_props}")
            draft = step_e_write_draft(
                accepted,
                rejected,
                proposals,
                sheet_paths,
                args.draft_json,
                args.heads_dir,
                args.mstcn2_dir,
                args.blend,
            )
            split = draft["suggested_split"]

    print_summary_table(accepted, proposals, split, sheet_paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
