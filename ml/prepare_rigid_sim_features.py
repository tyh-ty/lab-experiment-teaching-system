"""Fast GPU feature extractor for Blender 3D simulated rigid-body lab videos
(hooke_spring, parallelogram, microscope) under datasets/sim-rigid-b3d-20261130/.

Uses the exact ground-truth hand_boxes.json exported from MakeHuman MPFB (no RTMW needed),
so extracting RGB + DINOv2 + Hand features for 90 simulated videos takes ~3-4 minutes total.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import predict_universal_video as served
from extract_dinov2_features import WEIGHTS as DINO_WEIGHTS, encode as encode_dino_batch
from extract_hand_features import crop_square, fill_boxes
from lab_operation_image_probe import load_backbone
from real_lab_training import image_views

SIM_ROOT = ROOT / "datasets/sim-rigid-b3d-20261130"
FEAT_ROOT = ROOT / "output/sim-rigid-b3d-20261130/features"
EXPERIMENTS = ("hooke_spring", "parallelogram", "microscope", "optics")


def collect_sim_dirs(
    sim_root: Path = SIM_ROOT,
    exps: tuple[str, ...] = EXPERIMENTS,
    max_per_exp: int = 0,
) -> list[tuple[str, str, Path]]:
    items: list[tuple[str, str, Path]] = []
    for exp_id in exps:
        exp_dir = sim_root / exp_id
        if not exp_dir.is_dir():
            continue
        added = 0
        for vid_dir in sorted(exp_dir.iterdir()):
            if not vid_dir.is_dir():
                continue
            if (vid_dir / "info.json").is_file() and (vid_dir / "frames_5fps").is_dir() and (vid_dir / "hand_boxes.json").is_file():
                items.append((exp_id, vid_dir.name, vid_dir))
                added += 1
                if max_per_exp > 0 and added >= max_per_exp:
                    break
    return items


def extract_vjepa2_for_sim(
    items: list[tuple[str, str, Path]],
    feat_root: Path,
    device: torch.device,
) -> None:
    """Extract 0.5 Hz chronological V-JEPA 2 features for simulated frame sequences."""
    import extract_vjepa2_features as vj
    import extract_vjepa2_v5_corpus as vj_v5
    from transformers import VJEPA2ForVideoClassification

    vj_dir = feat_root / "vjepa2"
    vj_dir.mkdir(parents=True, exist_ok=True)
    todo = [(e, vid, vd) for e, vid, vd in items if not (vj_dir / f"{vid}.npz").is_file()]
    print(f"[Sim V-JEPA2] total={len(items)}, cached={len(items)-len(todo)}, todo={len(todo)} on {device}", flush=True)
    if not todo:
        return

    model = VJEPA2ForVideoClassification.from_pretrained(vj.WEIGHTS, local_files_only=True).eval().to(device)
    t_all = time.perf_counter()
    try:
        for idx, (exp_id, vid, vid_dir) in enumerate(todo, 1):
            t0 = time.perf_counter()
            frame_paths = sorted((vid_dir / "frames_5fps").glob("*.jpg"))
            if not frame_paths:
                frame_paths = sorted((vid_dir / "frames_5fps").glob("*.png"))
            frames_rgb = np.stack([vj_v5._resize_center_crop_rgb(cv2.imread(str(p))) for p in frame_paths])
            n_frames = len(frames_rgb)
            ends = np.arange(0, n_frames, vj_v5.CLIP_STEP, dtype=np.int64)
            if len(ends) == 0 or ends[-1] != n_frames - 1:
                ends = np.append(ends, n_frames - 1)
            feats = vj_v5._encode_chrono(model, frames_rgb, ends, device)
            np.savez_compressed(vj_dir / f"{vid}.npz", ends=ends, chrono=feats)
            if idx % 10 == 0 or idx == len(todo):
                print(
                    f"[Sim V-JEPA2 {idx:02d}/{len(todo)}] {vid} ({exp_id}) clips={len(ends)} in {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"[Sim V-JEPA2] Finished {len(todo)} videos in {time.perf_counter()-t_all:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract RGB+DINO+Hand (and optional V-JEPA2) features for Blender sim videos.")
    ap.add_argument("--sim-root", type=Path, default=SIM_ROOT)
    ap.add_argument("--feat-root", type=Path, default=FEAT_ROOT)
    ap.add_argument("--exp", type=str, default="", help="Comma-separated experiments to process (default: all).")
    ap.add_argument("--max-per-exp", type=int, default=0, help="Max sim videos per experiment (0 = all).")
    ap.add_argument("--extract-vjepa2", action="store_true", help="Also extract 0.5 Hz V-JEPA2 motion features.")
    ap.add_argument("--vjepa2-only", action="store_true", help="Only extract V-JEPA2 features (skip RGB/DINO).")
    args = ap.parse_args()

    exps = tuple(e.strip() for e in args.exp.split(",") if e.strip()) if args.exp.strip() else EXPERIMENTS
    items = collect_sim_dirs(args.sim_root, exps=exps, max_per_exp=args.max_per_exp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.vjepa2_only:
        extract_vjepa2_for_sim(items, args.feat_root, device)
        return

    rgb_dir = args.feat_root / "rgb"
    dino_dir = args.feat_root / "dino"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    todo = [(e, vid, vd) for e, vid, vd in items if not ((rgb_dir / f"{vid}.npy").is_file() and (dino_dir / f"{vid}.npz").is_file())]
    print(f"[RigidSim Feats] total={len(items)}, cached={len(items)-len(todo)}, todo={len(todo)} on {device}", flush=True)
    if todo:
        rgb_backbone = load_backbone(served.BACKBONE, device)
        dino_backbone = Dinov2Model.from_pretrained(DINO_WEIGHTS, local_files_only=True).eval().to(device)
        batch_frames = served.BATCH_FRAMES
        t_all = time.perf_counter()

        try:
            for idx, (exp_id, vid, vid_dir) in enumerate(todo, 1):
                t0 = time.perf_counter()
                frame_paths = sorted((vid_dir / "frames_5fps").glob("*.jpg"))
                if not frame_paths:
                    frame_paths = sorted((vid_dir / "frames_5fps").glob("*.png"))
                frames = [
                    cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                    for p in frame_paths
                ]
                if any(f is None for f in frames) or not frames:
                    raise OSError(f"Unreadable frames in {vid_dir}")
                n_frames = len(frames)

                raw_boxes = np.asarray(json.loads((vid_dir / "hand_boxes.json").read_text(encoding="utf-8")), dtype=np.float32)
                if len(raw_boxes) < n_frames:
                    pad = np.full((n_frames - len(raw_boxes), 4), np.nan, dtype=np.float32)
                    raw_boxes = np.concatenate((raw_boxes, pad), axis=0)
                boxes = fill_boxes(raw_boxes[:n_frames])
                present = np.isfinite(boxes[:, 0])

                rgb_chunks: list[np.ndarray] = []
                global_chunks: list[np.ndarray] = []
                for s in range(0, n_frames, batch_frames):
                    chunk = frames[s : s + batch_frames]
                    stacked = np.concatenate([image_views(f) for f in chunk])
                    with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                        enc_rgb = rgb_backbone(torch.from_numpy(stacked).to(device)).float().cpu().numpy()
                    rgb_chunks.append(enc_rgb.reshape(len(chunk), 1536))
                    enc_dino = encode_dino_batch(dino_backbone, stacked, device)
                    global_chunks.append(enc_dino.reshape(len(chunk), 1536))

                hand_features = np.zeros((n_frames, 768), dtype=np.float32)
                present_idx = np.flatnonzero(present)
                for s in range(0, len(present_idx), batch_frames * 2):
                    c_idx = present_idx[s : s + batch_frames * 2]
                    crops = np.stack([crop_square(frames[i], boxes[i]) for i in c_idx])
                    hand_features[c_idx] = encode_dino_batch(dino_backbone, crops, device)

                np.save(rgb_dir / f"{vid}.npy", np.concatenate(rgb_chunks).astype(np.float32))
                np.savez_compressed(
                    dino_dir / f"{vid}.npz",
                    **{
                        "global": np.concatenate(global_chunks).astype(np.float32),
                        "hand": hand_features,
                        "present": present.astype(bool),
                    },
                )
                if idx % 10 == 0 or idx == len(todo):
                    print(
                        f"[RigidSim {idx:02d}/{len(todo)}] {vid} ({exp_id}) frames={n_frames} "
                        f"hand={float(present.mean()):.1%} in {time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
        finally:
            del rgb_backbone, dino_backbone
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print(f"[RigidSim Feats] Finished {len(todo)} videos in {time.perf_counter()-t_all:.1f}s", flush=True)

    if args.extract_vjepa2:
        extract_vjepa2_for_sim(items, args.feat_root, device)


if __name__ == "__main__":
    main()
