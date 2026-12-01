"""Resumable feature extraction for the 13 KEEP videos in public-20261127-electricity-batch3.

Matches the exact feature format and directory layout of
`output/electricity-public-20261126-merged/features/`:
  - boxes/<bvid>.npy : float32 [N, 4]  normalized hand union boxes via .venv-mediapipe (NaN where absent/unsearched)
  - rgb/<bvid>.npy   : float32 [N, 1536] ViT RGB backbone features on 5 FPS PTS-resampled frames
  - dino/<bvid>.npz  : compressed npz with keys:
      - global  : float32 [N, 1536] DINOv2-base CLS tokens (pad + center views)
      - hand    : float32 [N, 768]  DINOv2-base CLS tokens on filled hand crops (zeros when absent)
      - present : bool    [N]       True where filled hand box is finite

All steps are resumable and use atomic file writes.
"""

from __future__ import annotations

import argparse
import csv
import json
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

DEFAULT_DATASET_DIR = ROOT / "datasets/public-20261127-electricity-batch3"
DEFAULT_MANIFEST = DEFAULT_DATASET_DIR / "manifest.json"
DEFAULT_FRAMES_ROOT = DEFAULT_DATASET_DIR / "frames_5fps"
DEFAULT_FRAMES_CSV = DEFAULT_DATASET_DIR / "frames.csv"
DEFAULT_FEATURES_DIR = ROOT / "output/public-20261127-electricity-batch3/features"
MEDIAPIPE_PYTHON = ROOT / (".venv-mediapipe/Scripts/python.exe" if os.name == "nt" else ".venv-mediapipe/bin/python")

RGB_FPS = 5.0
RGB_DIM = 1536
DINO_GLOBAL_DIM = 1536
DINO_HAND_DIM = 768
BATCH_FRAMES = 32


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


def write_frames_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["video_id", "frames_dir", "feature_frames"])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_keep_videos(manifest_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    keep_bvids = [str(b) for b in raw.get("keep_bvids", [])]
    by_bvid = {str(v["bvid"]): v for v in raw.get("videos", [])}
    if not keep_bvids:
        keep_bvids = [str(v["bvid"]) for v in raw.get("videos", []) if str(v.get("status", "")).upper() == "KEEP"]
    entries: list[dict[str, Any]] = []
    for bvid in keep_bvids:
        entry = by_bvid.get(bvid)
        if entry is None:
            raise KeyError(f"keep_bvid {bvid} not found in manifest videos list")
        video_path = Path(entry.get("local_path") or (manifest_path.parent / "raw" / f"{bvid}.mp4"))
        if not video_path.is_file():
            fallback = manifest_path.parent / "raw" / f"{bvid}.mp4"
            if fallback.is_file():
                video_path = fallback
            else:
                raise FileNotFoundError(f"Missing raw video for {bvid}: {video_path}")
        entries.append({"bvid": bvid, "video_path": video_path, "meta": entry})
    return entries


# ---------------------------------------------------------------------------
# Step 1: 5 FPS PTS-based frame extraction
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


def extract_frames_5fps(
    entries: list[dict[str, Any]],
    frames_root: Path,
    frames_csv: Path,
    only: str | None = None,
) -> list[dict[str, Any]]:
    from predict_universal_video import iter_timestamped_rgb_frames

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(entries, start=1):
        bvid = item["bvid"]
        video_path = item["video_path"]
        frames_dir = frames_root / bvid
        existing = _is_frames_done(video_path, frames_dir)
        if existing is not None:
            print(f"[Frames {idx:02d}/{len(entries)}] SKIP {bvid}: {existing} frames", flush=True)
            rows.append({"video_id": bvid, "frames_dir": str(frames_dir.resolve()), "feature_frames": existing})
            continue
        if only and bvid != only:
            continue

        t0 = time.monotonic()
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale in frames_dir.glob("frame_*.jpg"):
            stale.unlink()

        saved = 0
        for frame in iter_timestamped_rgb_frames(video_path):
            out_jpg = frames_dir / f"frame_{saved:06d}.jpg"
            if not cv2.imwrite(str(out_jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Failed to write frame {out_jpg}")
            saved += 1

        if saved <= 0:
            raise ValueError(f"{bvid}: extracted 0 frames from {video_path}")
        stat = video_path.stat()
        write_json_atomic(
            _frame_done_marker(frames_dir),
            {
                "video_id": bvid,
                "feature_frames": saved,
                "fps": RGB_FPS,
                "source_size": stat.st_size,
                "source_mtime_ns": stat.st_mtime_ns,
            },
        )
        print(
            f"[Frames {idx:02d}/{len(entries)}] DONE {bvid}: {saved} frames ({saved / RGB_FPS:.1f}s) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
        rows.append({"video_id": bvid, "frames_dir": str(frames_dir.resolve()), "feature_frames": saved})

    write_frames_csv(frames_csv, rows)
    print(f"[Frames] wrote {frames_csv} ({len(rows)} videos)", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _valid_boxes_npy(path: Path, expected_frames: int) -> bool:
    if not path.is_file():
        return False
    try:
        arr = np.load(path, allow_pickle=False)
        return arr.shape == (expected_frames, 4) and arr.dtype == np.float32
    except Exception:
        return False


def _valid_rgb_npy(path: Path, expected_frames: int) -> bool:
    if not path.is_file():
        return False
    try:
        arr = np.load(path, allow_pickle=False)
        return arr.shape == (expected_frames, RGB_DIM) and arr.dtype == np.float32 and bool(np.isfinite(arr).all())
    except Exception:
        return False


def _valid_dino_npz(path: Path, expected_frames: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as stored:
            if set(stored.files) != {"global", "hand", "present"}:
                return False
            g = stored["global"]
            h = stored["hand"]
            p = stored["present"]
            return (
                g.shape == (expected_frames, DINO_GLOBAL_DIM)
                and g.dtype == np.float32
                and bool(np.isfinite(g).all())
                and h.shape == (expected_frames, DINO_HAND_DIM)
                and h.dtype == np.float32
                and bool(np.isfinite(h).all())
                and p.shape == (expected_frames,)
                and p.dtype == np.bool_
            )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Step 2: Extract boxes (MediaPipe), RGB (GPU backbone), and DINOv2 (GPU)
# ---------------------------------------------------------------------------

def extract_features(
    rows: list[dict[str, Any]],
    frames_csv: Path,
    features_dir: Path,
    only: str | None = None,
) -> None:
    import torch

    target_rows = [r for r in rows if not only or r["video_id"] == only]
    boxes_dir = features_dir / "boxes"
    rgb_dir = features_dir / "rgb"
    dino_dir = features_dir / "dino"
    boxes_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    # 2a. Hand boxes via .venv-mediapipe (exact match to merged features)
    missing_boxes = [
        r for r in target_rows if not _valid_boxes_npy(boxes_dir / f"{r['video_id']}.npy", r["feature_frames"])
    ]
    if missing_boxes:
        if not MEDIAPIPE_PYTHON.is_file():
            raise FileNotFoundError(f"Missing MediaPipe venv python: {MEDIAPIPE_PYTHON}")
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
        print(f"[Boxes] running MediaPipe on {len(missing_boxes)} video(s)...", flush=True)
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        print(f"[Boxes] done in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        print(f"[Boxes] SKIP all {len(target_rows)} video(s) already valid", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] using {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # 2b. RGB backbone features (1536-d float32)
    missing_rgb = [
        r for r in target_rows if not _valid_rgb_npy(rgb_dir / f"{r['video_id']}.npy", r["feature_frames"])
    ]
    if missing_rgb:
        from lab_operation_image_probe import load_backbone
        from predict_universal_video import BACKBONE
        from real_lab_training import image_views

        print(f"[RGB] loading backbone ({BACKBONE}) on {device} for {len(missing_rgb)} video(s)...", flush=True)
        backbone = load_backbone(BACKBONE, device)
        try:
            for idx, r in enumerate(missing_rgb, start=1):
                bvid = r["video_id"]
                t0 = time.monotonic()
                paths = sorted(Path(r["frames_dir"]).glob("frame_*.jpg"))
                if len(paths) != r["feature_frames"]:
                    raise ValueError(f"{bvid}: expected {r['feature_frames']} jpgs, found {len(paths)}")
                chunks: list[np.ndarray] = []
                for start in range(0, len(paths), BATCH_FRAMES):
                    views = []
                    for path in paths[start : start + BATCH_FRAMES]:
                        frame = cv2.imread(str(path))
                        if frame is None:
                            raise ValueError(f"Unreadable frame {path}")
                        views.append(image_views(frame))
                    batch = torch.from_numpy(np.concatenate(views)).to(device)
                    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                        encoded = backbone(batch).float().cpu().numpy()
                    chunks.append(encoded.reshape(len(views), RGB_DIM))
                features = np.concatenate(chunks).astype(np.float32)
                if not np.isfinite(features).all():
                    raise ValueError(f"{bvid}: non-finite values detected in RGB features")
                save_npy_atomic(rgb_dir / f"{bvid}.npy", features)
                print(
                    f"[RGB {idx:02d}/{len(missing_rgb)}] DONE {bvid}: {features.shape} in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        finally:
            del backbone
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        print(f"[RGB] SKIP all {len(target_rows)} video(s) already valid", flush=True)

    # 2c. DINOv2-base global + hand features
    missing_dino = [
        r for r in target_rows if not _valid_dino_npz(dino_dir / f"{r['video_id']}.npz", r["feature_frames"])
    ]
    if missing_dino:
        from extract_dinov2_features import WEIGHTS as DINO_WEIGHTS
        from extract_dinov2_features import encode_video as encode_dino_video
        from extract_hand_features import fill_boxes
        from transformers import Dinov2Model

        print(f"[DINOv2] loading DINOv2-base ({DINO_WEIGHTS}) on {device} for {len(missing_dino)} video(s)...", flush=True)
        model = Dinov2Model.from_pretrained(DINO_WEIGHTS, local_files_only=True).eval().to(device)
        try:
            for idx, r in enumerate(missing_dino, start=1):
                bvid = r["video_id"]
                t0 = time.monotonic()
                paths = sorted(Path(r["frames_dir"]).glob("frame_*.jpg"))
                raw_boxes = np.load(boxes_dir / f"{bvid}.npy", allow_pickle=False)
                if len(raw_boxes) != len(paths):
                    raise ValueError(f"{bvid}: boxes length {len(raw_boxes)} != frames {len(paths)}")
                filled = fill_boxes(raw_boxes)
                global_feat, hand_feat = encode_dino_video(paths, filled, model, device)
                present = np.isfinite(filled[:, 0]).astype(np.bool_)
                global_feat = global_feat.astype(np.float32)
                hand_feat = hand_feat.astype(np.float32)
                if not np.isfinite(global_feat).all() or not np.isfinite(hand_feat).all():
                    raise ValueError(f"{bvid}: non-finite values detected in DINOv2 features")
                save_npz_atomic(
                    dino_dir / f"{bvid}.npz",
                    **{"global": global_feat, "hand": hand_feat, "present": present},
                )
                print(
                    f"[DINOv2 {idx:02d}/{len(missing_dino)}] DONE {bvid}: "
                    f"frames={len(paths)} present={present.mean():.1%} in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    else:
        print(f"[DINOv2] SKIP all {len(target_rows)} video(s) already valid", flush=True)


# ---------------------------------------------------------------------------
# Step 3: Verification & summary table
# ---------------------------------------------------------------------------

def verify_and_summarize(
    rows: list[dict[str, Any]],
    features_dir: Path,
    only: str | None = None,
) -> list[dict[str, Any]]:
    target_rows = [r for r in rows if not only or r["video_id"] == only]
    boxes_dir = features_dir / "boxes"
    rgb_dir = features_dir / "rgb"
    dino_dir = features_dir / "dino"

    summary: list[dict[str, Any]] = []
    for r in target_rows:
        bvid = r["video_id"]
        n = r["feature_frames"]
        boxes_path = boxes_dir / f"{bvid}.npy"
        rgb_path = rgb_dir / f"{bvid}.npy"
        dino_path = dino_dir / f"{bvid}.npz"

        boxes = np.load(boxes_path, allow_pickle=False)
        rgb = np.load(rgb_path, allow_pickle=False)
        with np.load(dino_path, allow_pickle=False) as dino:
            keys = set(dino.files)
            g = dino["global"]
            h = dino["hand"]
            p = dino["present"]

        assert boxes.shape == (n, 4) and boxes.dtype == np.float32, f"{bvid}: bad boxes {boxes.shape} {boxes.dtype}"
        assert rgb.shape == (n, RGB_DIM) and rgb.dtype == np.float32, f"{bvid}: bad rgb {rgb.shape} {rgb.dtype}"
        assert np.isfinite(rgb).all(), f"{bvid}: NaN/Inf in rgb"
        assert keys == {"global", "hand", "present"}, f"{bvid}: unexpected dino keys {keys}"
        assert g.shape == (n, DINO_GLOBAL_DIM) and g.dtype == np.float32, f"{bvid}: bad dino.global {g.shape} {g.dtype}"
        assert h.shape == (n, DINO_HAND_DIM) and h.dtype == np.float32, f"{bvid}: bad dino.hand {h.shape} {h.dtype}"
        assert p.shape == (n,) and p.dtype == np.bool_, f"{bvid}: bad dino.present {p.shape} {p.dtype}"
        assert np.isfinite(g).all(), f"{bvid}: NaN/Inf in dino.global"
        assert np.isfinite(h).all(), f"{bvid}: NaN/Inf in dino.hand"

        summary.append(
            {
                "bvid": bvid,
                "frames": n,
                "duration_s": round(n / RGB_FPS, 1),
                "hand_present_rate": float(p.mean()) if n > 0 else 0.0,
            }
        )

    print("\n| bvid | frames | duration_s | hand_present_rate |", flush=True)
    print("| :--- | ---: | ---: | ---: |", flush=True)
    for item in summary:
        print(
            f"| {item['bvid']} | {item['frames']} | {item['duration_s']:.1f} | {item['hand_present_rate']:.1%} |",
            flush=True,
        )
    total_frames = sum(x["frames"] for x in summary)
    mean_present = float(np.mean([x["hand_present_rate"] for x in summary])) if summary else 0.0
    print(
        f"\nVerified {len(summary)} video(s): total_frames={total_frames} "
        f"({total_frames / RGB_FPS:.1f}s), mean_hand_present_rate={mean_present:.1%}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--frames-root", type=Path, default=DEFAULT_FRAMES_ROOT)
    parser.add_argument("--frames-csv", type=Path, default=DEFAULT_FRAMES_CSV)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--only", type=str, default=None, help="Process a single bvid")
    parser.add_argument("--verify-only", action="store_true", help="Skip extraction and only verify outputs")
    args = parser.parse_args()

    t_start = time.monotonic()
    entries = load_keep_videos(args.manifest)
    print(f"[Init] loaded {len(entries)} KEEP videos from {args.manifest}", flush=True)

    if args.verify_only:
        with args.frames_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = [
                {"video_id": r["video_id"], "frames_dir": r["frames_dir"], "feature_frames": int(r["feature_frames"])}
                for r in csv.DictReader(stream)
            ]
    else:
        rows = extract_frames_5fps(entries, args.frames_root, args.frames_csv, only=args.only)
        extract_features(rows, args.frames_csv, args.features_dir, only=args.only)

    verify_and_summarize(rows, args.features_dir, only=args.only)
    print(f"[Done] total elapsed: {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
