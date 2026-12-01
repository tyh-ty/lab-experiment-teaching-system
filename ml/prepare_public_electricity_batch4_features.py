"""Resumable feature extraction for the 12 clean Batch 4 videos in public-20261127-electricity-batch4.

Thin wrapper around `prepare_public_electricity_batch3_features.py` producing the exact
feature layout of `output/electricity-public-20261127-real24-merged/features/`:
  - boxes/<bvid>.npy : float32 [N, 4]
  - rgb/<bvid>.npy   : float32 [N, 1536]
  - dino/<bvid>.npz  : keys {global: float32 [N, 1536], hand: float32 [N, 768], present: bool [N]}
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))

from prepare_public_electricity_batch3_features import (  # noqa: E402
    extract_features,
    extract_frames_5fps,
    verify_and_summarize,
)

DEFAULT_DATASET_DIR = ROOT / "datasets/public-20261127-electricity-batch4"
DEFAULT_RAW_DIR = DEFAULT_DATASET_DIR / "raw"
DEFAULT_FRAMES_ROOT = DEFAULT_DATASET_DIR / "frames_5fps"
DEFAULT_FRAMES_CSV = DEFAULT_DATASET_DIR / "frames.csv"
DEFAULT_FEATURES_DIR = ROOT / "output/public-20261127-electricity-batch4/features"

# Exact 12 clean Batch 4 BVIDs (excluding BV1WA4m1c7mx in train13 and BV1zP4y1T7yE dup of BV13j421o7c5).
EXCLUDED_BVIDS = frozenset({"BV1WA4m1c7mx", "BV1zP4y1T7yE"})
CLEAN_BATCH4_BVIDS: tuple[str, ...] = (
    "BV18bQUBEEQW",
    "BV1mw9wYZETW",
    "BV1dr421s7Nr",
    "BV1mb421q7hE",
    "BV1WoXkBfE9p",
    "BV19bDGBUE89",
    "BV18wdfBHENa",
    "BV1Nm4y1473e",
    "BV1oS4y1176q",
    "BV1NkZsYeEiT",
    "BV1FK421Y7V3",
    "BV1JJ4m187TJ",
)


def load_batch4_videos(raw_dir: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for bvid in CLEAN_BATCH4_BVIDS:
        if bvid in EXCLUDED_BVIDS:
            raise ValueError(f"Excluded bvid encountered: {bvid}")
        video_path = raw_dir / f"{bvid}.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing raw video for {bvid}: {video_path}")
        entries.append({"bvid": bvid, "video_path": video_path, "meta": {"bvid": bvid}})
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--frames-root", type=Path, default=DEFAULT_FRAMES_ROOT)
    parser.add_argument("--frames-csv", type=Path, default=DEFAULT_FRAMES_CSV)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--only", type=str, default=None, help="Process a single bvid")
    parser.add_argument("--verify-only", action="store_true", help="Skip extraction and only verify outputs")
    args = parser.parse_args()

    t_start = time.monotonic()
    entries = load_batch4_videos(args.raw_dir)
    print(f"[Init] loaded {len(entries)} clean Batch 4 videos from {args.raw_dir}", flush=True)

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
