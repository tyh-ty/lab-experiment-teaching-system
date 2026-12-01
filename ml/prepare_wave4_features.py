"""Wave 4 wetlab boost (thermodynamics, titration, dna):
1. Strict zero-leakage validation (BVID + uploader against all heldout/blind sets) & protocol label validation.
2. Resumable single-pass GPU extraction of RGB + DINO + Hand features -> output/wave4-wetlab-boost-20261129/features/.
3. Resumable 0.5 Hz causal V-JEPA 2 extraction -> output/vjepa2-v5-20261129/features/.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import VJEPA2ForVideoClassification

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import experiment_evaluation as ev
import extract_vjepa2_features as vj
import extract_vjepa2_v5_corpus as vj_v5
import predict_universal_video as served
import run_confirm_v2 as confirm_v2
import run_real33_experiment as real33
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import run_wave3_all as w3

ANN_DIR = ROOT / "ml/annotations"
OUT_ROOT = ROOT / "output/wave4-wetlab-boost-20261129"
FEAT_DIR = OUT_ROOT / "features"
VJEPA_OUT_DIR = ROOT / "output/vjepa2-v5-20261129/features"
EXPERIMENTS = ("thermodynamics", "titration", "dna")


def collect_heldout_ids_and_uploaders() -> tuple[set[str], set[str]]:
    heldout_ids: set[str] = set()
    heldout_uploaders: set[str] = set()

    for p in (real33.ANN_BLIND_V1, real33.ANN_BLIND_V2):
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            heldout_ids.update(d.get("videos", {}).keys())
            heldout_ids.update(d.get("holdout", []))

    for recs in confirm_v2.load_confirm_records().values():
        for r in recs:
            heldout_ids.add(str(r["bvid"]).strip())
            up = str(r.get("uploader") or "").strip()
            if up:
                heldout_uploaders.add(up)

    for r in w1.load_wave1_records():
        if r["split"] == "blind":
            heldout_ids.add(str(r["bvid"]).strip())
            up = str(r.get("uploader") or "").strip()
            if up:
                heldout_uploaders.add(up)

    for r in w2.load_wave2_records():
        if r["split"] == "blind":
            heldout_ids.add(str(r["bvid"]).strip())
            up = str(r.get("uploader") or "").strip()
            if up:
                heldout_uploaders.add(up)

    for recs in w3.load_wave3_records().values():
        for r in recs:
            if r["split"] in ("blind", "eval"):
                heldout_ids.add(str(r["bvid"]).strip())
                up = str(r.get("uploader") or "").strip()
                if up:
                    heldout_uploaders.add(up)

    return heldout_ids, heldout_uploaders


def load_wave4_records(experiments: tuple[str, ...] = EXPERIMENTS) -> list[dict[str, Any]]:
    heldout_ids, heldout_uploaders = collect_heldout_ids_and_uploaders()
    records: list[dict[str, Any]] = []
    seen_bvid: set[str] = set()

    for exp_id in experiments:
        fp = ANN_DIR / f"_wave4_{exp_id}.json"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Wave 4 annotation file: {fp}")
        data = json.loads(fp.read_text(encoding="utf-8"))
        proto = ev.build_protocol(exp_id)
        allowed = {l for s in proto["steps"] for l in s["acceptedLabels"]} | {"background"}

        for v in data.get("videos", []):
            bvid = str(v["bvid"]).strip()
            uploader = str(v.get("uploader") or "").strip()
            if bvid in heldout_ids:
                raise RuntimeError(f"LEAKAGE DETECTED (BVID): {bvid} ({exp_id}) is in heldout set!")
            if uploader and uploader in heldout_uploaders:
                raise RuntimeError(f"LEAKAGE DETECTED (UPLOADER): {uploader} ({bvid}, {exp_id}) is in heldout set!")
            if bvid in seen_bvid:
                raise RuntimeError(f"DUPLICATE BVID in Wave 4: {bvid}")
            seen_bvid.add(bvid)

            local_path = Path(str(v["local_path"]))
            if not local_path.is_file():
                raise FileNotFoundError(f"Missing video file for {bvid}: {local_path}")

            segs = v.get("segments") or []
            if not segs:
                raise ValueError(f"No segments annotated for {bvid} ({exp_id})")
            for seg in segs:
                s, e, lbl = float(seg[0]), float(seg[1]), str(seg[2])
                if lbl not in allowed:
                    raise ValueError(f"Invalid label {lbl!r} in {bvid} ({exp_id}); allowed={sorted(allowed)}")
                if e <= s:
                    raise ValueError(f"Invalid segment [{s}, {e}] in {bvid}")

            records.append({
                "bvid": bvid,
                "uploader": uploader,
                "experiment": exp_id,
                "split": "train",
                "duration_s": float(v["duration_s"]),
                "local_path": str(local_path),
                "segments": segs,
            })

    return records


def extract_rgb_dino(records: list[dict[str, Any]], device: torch.device) -> None:
    from extract_dinov2_features import WEIGHTS as DINO_WEIGHTS, encode as encode_dino_batch
    from extract_hand_features import crop_square, fill_boxes
    from lab_operation_image_probe import load_backbone
    from real_lab_training import image_views
    from transformers import Dinov2Model
    import rtmw_hand_boxes

    rgb_dir = FEAT_DIR / "rgb"
    dino_dir = FEAT_DIR / "dino"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    todo = [r for r in records if not ((rgb_dir / f"{r['bvid']}.npy").is_file() and (dino_dir / f"{r['bvid']}.npz").is_file())]
    print(f"[Wave4 RGB+DINO FAST] total={len(records)}, cached={len(records)-len(todo)}, todo={len(todo)} on {device}", flush=True)
    if not todo:
        return

    rtmw_model = rtmw_hand_boxes.get_wholebody_model()
    rgb_backbone = load_backbone(served.BACKBONE, device)
    dino_backbone = Dinov2Model.from_pretrained(DINO_WEIGHTS, local_files_only=True).eval().to(device)
    batch_frames = served.BATCH_FRAMES

    t_all = time.perf_counter()
    try:
        for idx, rec in enumerate(todo, 1):
            bvid = rec["bvid"]
            t0 = time.perf_counter()
            frames: list[np.ndarray] = []
            rgb_chunks: list[np.ndarray] = []
            global_chunks: list[np.ndarray] = []
            views_batch: list[np.ndarray] = []
            raw_boxes: list[np.ndarray] = []

            def flush_batch() -> None:
                stacked = np.concatenate(views_batch)
                with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                    enc_rgb = rgb_backbone(torch.from_numpy(stacked).to(device)).float().cpu().numpy()
                rgb_chunks.append(enc_rgb.reshape(len(views_batch), 1536))
                enc_dino = encode_dino_batch(dino_backbone, stacked, device)
                global_chunks.append(enc_dino.reshape(len(views_batch), 1536))
                views_batch.clear()

            hand_stride = 5  # 1 Hz hand tracking (well within MAX_FILL_FRAMES=10 / 2s fill window)
            for f_idx, frame in enumerate(served.iter_timestamped_rgb_frames(Path(rec["local_path"]))):
                frames.append(frame)
                views_batch.append(image_views(frame))
                if f_idx % hand_stride == 0:
                    raw_boxes.append(rtmw_hand_boxes.infer_frame_box(frame, model=rtmw_model))
                else:
                    raw_boxes.append(np.full(4, np.nan, np.float32))
                if len(views_batch) == batch_frames:
                    flush_batch()
            if views_batch:
                flush_batch()

            n_frames = len(frames)
            if n_frames == 0:
                raise ValueError(f"No decoded frames for {bvid}")
            rgb = np.concatenate(rgb_chunks).astype(np.float32)
            global_features = np.concatenate(global_chunks).astype(np.float32)
            boxes = fill_boxes(np.stack(raw_boxes).astype(np.float32))
            present = np.isfinite(boxes[:, 0])
            hand_features = np.zeros((n_frames, 768), dtype=np.float32)

            present_indices = np.flatnonzero(present)
            for s in range(0, len(present_indices), batch_frames * 2):
                chunk_idx = present_indices[s : s + batch_frames * 2]
                crops = np.stack([crop_square(frames[i], boxes[i]) for i in chunk_idx])
                hand_features[chunk_idx] = encode_dino_batch(dino_backbone, crops, device)

            np.save(rgb_dir / f"{bvid}.npy", rgb)
            np.savez_compressed(
                dino_dir / f"{bvid}.npz",
                **{"global": global_features, "hand": hand_features, "present": present.astype(bool)},
            )
            del frames
            print(
                f"[RGB+DINO {idx:02d}/{len(todo)}] DONE {bvid} ({rec['experiment']}) "
                f"frames={n_frames} hand={float(present.mean()):.1%} in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    finally:
        del rgb_backbone, dino_backbone
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[Wave4 RGB+DINO FAST] Finished {len(todo)} videos in {time.perf_counter()-t_all:.1f}s", flush=True)


def extract_vjepa2(records: list[dict[str, Any]], device: torch.device) -> None:
    VJEPA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not (VJEPA_OUT_DIR / f"{r['bvid']}.npz").is_file()]
    print(f"[Wave4 V-JEPA2] total={len(records)}, cached={len(records)-len(todo)}, todo={len(todo)} on {device}", flush=True)
    if not todo:
        return

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = VJEPA2ForVideoClassification.from_pretrained(vj.WEIGHTS, local_files_only=True).eval().to(device)
    t_all = time.perf_counter()
    for idx, rec in enumerate(todo, 1):
        bvid = rec["bvid"]
        t0 = time.perf_counter()
        rgb_frames = [vj_v5._resize_center_crop_rgb(f) for f in served.iter_timestamped_rgb_frames(Path(rec["local_path"]))]
        arr = np.stack(rgb_frames, axis=0)
        ends = vj.clip_ends(len(arr), step=vj_v5.CLIP_STEP)
        feats = vj_v5._encode_chrono(model, arr, ends, device)
        np.savez_compressed(
            VJEPA_OUT_DIR / f"{bvid}.npz",
            ends=ends.astype(np.int32),
            n_frames=np.int32(len(arr)),
            features=feats,
        )
        print(
            f"[V-JEPA2 {idx:02d}/{len(todo)}] DONE {bvid} ({rec['experiment']}) "
            f"frames={len(arr)} clips={len(ends)} in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    print(f"[Wave4 V-JEPA2] Finished {len(todo)} videos in {time.perf_counter()-t_all:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=str, default="thermodynamics,titration,dna")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    exps = tuple(x.strip() for x in args.experiments.split(",") if x.strip())
    records = load_wave4_records(exps)
    counts = {e: sum(1 for r in records if r["experiment"] == e) for e in exps}
    print(f"[Wave4 Validated] Zero leakage confirmed! Total={len(records)} | {counts}", flush=True)
    if args.validate_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_rgb_dino(records, device)
    extract_vjepa2(records, device)


if __name__ == "__main__":
    main()
