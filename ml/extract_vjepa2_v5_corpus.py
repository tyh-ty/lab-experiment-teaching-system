"""Extract sparse 0.5 Hz (step=10 at 5 FPS) chronological V-JEPA 2 (weights/vjepa2-vitl-ssv2) features
for all Wave 1, Wave 2, Wave 3, confirm_v2, and Electricity Blind v2 videos into output/vjepa2-v5-20261129/features/.
Resumable per video; shares exact 256px center-crop & 16-frame causal clip convention as extract_vjepa2_features.py.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import VJEPA2ForVideoClassification

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import extract_vjepa2_features as vj
import predict_universal_video as served
import run_confirm_v2 as confirm_v2
import run_real33_experiment as real33
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import run_wave3_all as w3

OUT_DIR = ROOT / "output/vjepa2-v5-20261129/features"
CLIP_STEP = 10  # 0.5 Hz at 5 FPS


def _resize_center_crop_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    scale = vj.SIZE / min(h, w)
    resized = cv2.resize(frame_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    top, left = (resized.shape[0] - vj.SIZE) // 2, (resized.shape[1] - vj.SIZE) // 2
    return resized[top : top + vj.SIZE, left : left + vj.SIZE, ::-1].copy()


@torch.inference_mode()
def _encode_chrono(model, frames: np.ndarray, ends: np.ndarray, device: torch.device) -> np.ndarray:
    out = []
    for start in range(0, len(ends), vj.BATCH):
        batch_ends = ends[start : start + vj.BATCH]
        clips = np.stack([frames[vj.clip_indices(int(end))] for end in batch_ends])
        clips = clips.transpose(0, 1, 4, 2, 3).astype(np.float32) / 255.0
        tensor = torch.from_numpy((clips - vj.MEAN) / vj.STD).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            tokens = model.vjepa2(pixel_values_videos=tensor, skip_predictor=True).last_hidden_state
            pooled = model.pooler(tokens)
        out.append(torch.cat([tokens.mean(1), pooled], dim=1).float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def collect_specs() -> list[tuple[str, Path, str]]:
    specs: list[tuple[str, Path, str]] = []
    seen: set[str] = set()

    def _add(bvid: str, local_path: str | Path, tag: str) -> None:
        if bvid in seen:
            return
        p = Path(local_path)
        if not p.is_file():
            return
        seen.add(bvid)
        specs.append((bvid, p, tag))

    for r in w1.load_wave1_records():
        _add(r["bvid"], r["local_path"], f"w1/{r['experiment']}")
    for r in w2.load_wave2_records():
        _add(r["bvid"], r["local_path"], f"w2/{r['experiment']}")
    for exp_id, recs in w3.load_wave3_records().items():
        for r in recs:
            _add(r["bvid"], r["local_path"], f"w3/{exp_id}")
    for exp_id, recs in confirm_v2.load_confirm_records().items():
        for r in recs:
            _add(r["bvid"], r["local_path"], f"c2/{exp_id}")

    # Also Electricity Blind v2 (3 videos)
    if real33.ANN_BLIND_V2.is_file():
        ann_b2 = json.loads(real33.ANN_BLIND_V2.read_text(encoding="utf-8"))
        b2_root = ROOT / ann_b2.get("root", "")
        for rel in ann_b2.get("videos", {}):
            vid = Path(rel).stem
            p = b2_root / rel
            if p.is_dir() and (p / "video.mp4").is_file():
                p = p / "video.mp4"
            if not p.is_file():
                matches = list((ROOT / "datasets").rglob(f"{vid}.mp4")) + list((ROOT / "datasets").rglob(f"{vid}/video.mp4"))
                if matches:
                    p = matches[0]
            _add(vid, p, "elec_b2")
    return specs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = collect_specs()
    todo = [(vid, p, tag) for vid, p, tag in specs if not (OUT_DIR / f"{vid}.npz").is_file()]
    print(f"[VJEPA2 v5] Total={len(specs)}, already_cached={len(specs)-len(todo)}, todo={len(todo)} on {device}", flush=True)
    if not todo:
        return

    model = VJEPA2ForVideoClassification.from_pretrained(vj.WEIGHTS, local_files_only=True).eval().to(device)
    t_all = time.perf_counter()
    for idx, (vid, vp, tag) in enumerate(todo, 1):
        t0 = time.perf_counter()
        rgb_frames = [_resize_center_crop_rgb(f) for f in served.iter_timestamped_rgb_frames(vp)]
        arr = np.stack(rgb_frames, axis=0)
        ends = vj.clip_ends(len(arr), step=CLIP_STEP)
        feats = _encode_chrono(model, arr, ends, device)
        np.savez_compressed(
            OUT_DIR / f"{vid}.npz",
            ends=ends.astype(np.int32),
            n_frames=np.int32(len(arr)),
            features=feats,
        )
        print(f"[VJEPA2 {idx:02d}/{len(todo)}] DONE {vid} ({tag}) frames={len(arr)} clips={len(ends)} in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"[VJEPA2 v5] Finished {len(todo)} videos in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
