"""Wave 3B: Train 5-seed Wave 2 wet-lab MS-TCN++ (w=0.20) on cached features & ablate vs heads-only,
plus quick recognition/decoding diagnostic on user parallelogram video 876e2cf8.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import experiment_evaluation as ev
import predict_universal_video as served
import run_electricity_b3d100_mstcn2 as mstcn
import run_wave2_wetlab as w2
import temporal_viterbi_eval as tve
import train_universal_electricity_round as round_data
from mstcn2_model import FrameFeatureStore

OUT_ROOT = w2.OUT_ROOT
FEAT_DIR = w2.FEAT_DIR
HEADS_DIR = w2.HEADS_DIR
MSTCN_DIR = OUT_ROOT / "mstcn2_5seed"
NUM_SEEDS = 5
SEEDS = tuple(mstcn.SEED + i for i in range(NUM_SEEDS))
FEATURE_SET = "dino_hand_rgb"
MSTCN2_CFG = dict(mstcn.DEFAULT_MSTCN2_CONFIG)
TRAIN_STEPS = mstcn.TRAIN_STEPS
W_BLEND = 0.20


def train_5seed_wetlab_mstcn2(records: list[dict[str, Any]], device: torch.device) -> None:
    MSTCN_DIR.mkdir(parents=True, exist_ok=True)
    actions = list(round_data.semantic.ACTIONS)
    missing = [
        i for i in range(NUM_SEEDS)
        if not ((MSTCN_DIR / f"member-{i}.safetensors").is_file() and (MSTCN_DIR / f"member-{i}-normalization.npz").is_file())
    ]
    cfg_path = MSTCN_DIR / "config.json"
    if not missing and cfg_path.is_file():
        print("[Wave3B] SKIP 5-seed wetlab MS-TCN++ already exists", flush=True)
        return

    backbone = round_data.LazyBackbone(round_data.semantic.BACKBONE, device)
    try:
        ann_train, _, pend_train, _ = round_data.load_frozen_dataset(backbone, device)
    finally:
        backbone.release()
    frozen_train = ann_train + pend_train
    w2_train = w2.build_wave2_video_dicts(records, actions, split_filter="train")
    train_videos = frozen_train + w2_train

    store = FrameFeatureStore(FEATURE_SET, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, frozen_train, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, w2_train, FEAT_DIR / "dino")

    for idx in missing:
        seed = SEEDS[idx]
        t0 = time.monotonic()
        model, mean, std = mstcn.fit_mstcn2_joint(
            train_videos,
            len(actions),
            MSTCN2_CFG,
            device,
            seed,
            feature_store=store,
            sim_ids=set(),
            sim_weight=1.0,
            train_steps=TRAIN_STEPS,
            background_index=actions.index("background"),
            stratified_real_ratio=0.0,
            real_only_stats=True,
        )
        mstcn.save_mstcn2_member(MSTCN_DIR, idx, model, mean, std)
        print(f"[Wave3B] saved MS-TCN++ member-{idx} (seed={seed}) in {time.monotonic() - t0:.1f}s", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cfg_payload = {
        "actions": actions,
        "arch": "mstcn2",
        "feature_set": FEATURE_SET,
        "base_head": "v3_dino_oof",
        "blend": W_BLEND,
        "train_videos": len(train_videos),
        "train_steps": TRAIN_STEPS,
        **MSTCN2_CFG,
    }
    cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")


def eval_ablation(records: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    classes = list(round_data.semantic.ACTIONS)
    w2_v3, _ = served.load_members(HEADS_DIR / "universal-v3", device)
    w2_tcn, _, _ = served.load_mstcn2_members(MSTCN_DIR, device)
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)

    report: dict[str, Any] = {"by_experiment": {}}
    print("\n=== WAVE 3B ABLATION: Wave2 Heads-Only vs Wave2 Heads + MS-TCN++ (w=0.20), Viterbi o=1.0 ===")
    print(f"{'Experiment':15s} | {'Mode':22s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 92)

    for exp_id in w2.EXPERIMENTS:
        proto = ev.build_protocol(exp_id)
        allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
        blind_recs = [r for r in records if r["experiment"] == exp_id and r["split"] == "blind"]
        exp_res: dict[str, Any] = {}

        for mode_name in ("heads_only_vit", "heads_plus_mstcn2_w20"):
            tot_correct = tot_win = 0
            all_gt, all_pred = [], []
            f25_tp = f25_fp = f25_fn = 0
            f50_tp = f50_fp = f50_fn = 0
            grd_hits = grd_tot = 0
            edits = []

            for rec in blind_recs:
                bvid = rec["bvid"]
                rgb = np.load(FEAT_DIR / "rgb" / f"{bvid}.npy").astype(np.float32)
                with np.load(FEAT_DIR / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
                    g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)

                p_v3, times = served.classify(rgb, w2_v3, device)
                p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=HEADS_DIR / "dino-candidate")
                p_heads, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
                if mode_name == "heads_plus_mstcn2_w20":
                    p_tcn = served.predict_mstcn2(rgb, g, h, p, times, w2_tcn, device)
                    probs = W_BLEND * p_tcn + (1.0 - W_BLEND) * p_heads
                else:
                    probs = p_heads

                obs = served.recognize(probs, times, classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
                gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
                pred_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]

                gt_lbls, pr_lbls = [], []
                for t in times:
                    gl = next((s["label"] for s in gt_segs if s["start"] <= t < s["end"]), "background")
                    pl = next((s["label"] for s in pred_segs if s["start"] <= t < s["end"]), "background")
                    gt_lbls.append(gl)
                    pr_lbls.append(pl)
                tot_correct += sum(a == b for a, b in zip(gt_lbls, pr_lbls))
                tot_win += len(times)
                all_gt.extend(gt_lbls)
                all_pred.extend(pr_lbls)

                f1s = tve.segment_f1_at_tiou(pred_segs, gt_segs, thresholds=(0.25, 0.50))
                f25_tp += f1s[0.25]["tp"]; f25_fp += f1s[0.25]["fp"]; f25_fn += f1s[0.25]["fn"]
                f50_tp += f1s[0.50]["tp"]; f50_fp += f1s[0.50]["fp"]; f50_fn += f1s[0.50]["fn"]
                edits.append(tve.edit_score(pred_segs, gt_segs))
                sm = tve.time_grounded_step_metrics(pred_segs, gt_segs, proto)
                grd_hits += sm["grounded"]["hit"] + sm["grounded"]["reject"]
                grd_tot += len(proto["steps"])

            target_lbls = sorted(set(allowed) | {"background"})
            cls_f1 = {}
            for lbl in target_lbls:
                tp = sum(a == lbl and b == lbl for a, b in zip(all_gt, all_pred))
                fp = sum(a != lbl and b == lbl for a, b in zip(all_gt, all_pred))
                fn = sum(a == lbl and b != lbl for a, b in zip(all_gt, all_pred))
                cls_f1[lbl] = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            f25 = (2 * f25_tp) / (2 * f25_tp + f25_fp + f25_fn) if (2 * f25_tp + f25_fp + f25_fn) else 0.0
            f50 = (2 * f50_tp) / (2 * f50_tp + f50_fp + f50_fn) if (2 * f50_tp + f50_fp + f50_fn) else 0.0
            row = {
                "window_acc": tot_correct / max(tot_win, 1),
                "macro_f1": float(np.mean(list(cls_f1.values()))),
                "grounded_step": grd_hits / max(grd_tot, 1),
                "f1@0.25": f25,
                "f1@0.50": f50,
                "edit": float(np.mean(edits)) if edits else 0.0,
            }
            exp_res[mode_name] = row
            print(f"{exp_id:15s} | {mode_name:22s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")
        report["by_experiment"][exp_id] = exp_res

    (OUT_ROOT / "wave3b_mstcn2_ablation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def diagnose_user_parallelogram_876e2cf8(device: torch.device) -> None:
    d = ROOT / "backend/output/experiment-inference/876e2cf8d013499985313b0f724433fe"
    if not d.is_dir():
        return
    import cv2
    from lab_operation_image_probe import load_backbone
    from real_lab_training import image_views

    dino_p = next((d / "dino_features_pts_v1").glob("*.npz"))
    frames = sorted((d / "frames_5fps_pts_v1").glob("*.jpg"))
    backbone = load_backbone(served.BACKBONE, device)
    chunks, batch = [], []
    for fp in frames:
        img = cv2.cvtColor(cv2.imread(str(fp)), cv2.COLOR_BGR2RGB)
        batch.append(image_views(img))
        if len(batch) == served.BATCH_FRAMES:
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                enc = backbone(torch.from_numpy(np.concatenate(batch)).to(device)).float().cpu().numpy()
            chunks.append(enc.reshape(len(batch), 1536))
            batch.clear()
    if batch:
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            enc = backbone(torch.from_numpy(np.concatenate(batch)).to(device)).float().cpu().numpy()
        chunks.append(enc.reshape(len(batch), 1536))
    rgb = np.concatenate(chunks).astype(np.float32)
    with np.load(dino_p, allow_pickle=False) as z:
        g, h, p = z["global"].astype(np.float32), z["hand"].astype(np.float32), z["present"].astype(bool)

    pf_dir = ROOT / "backend/models/physics-force-specialist"
    v3, classes = served.load_members(pf_dir / "universal-v3", device)
    p_v3, times = served.classify(rgb, v3, device)
    p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=pf_dir / "dino-candidate")
    probs, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)

    proto = ev.build_protocol("parallelogram")
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    print("\n=== DIAGNOSTIC: User Parallelogram Video 876e2cf8 ===", flush=True)
    print(f"Frames={len(rgb)}, hand_present={float(p.mean()):.1%}", flush=True)
    for lbl in ("pull_scale", "handle_equipment", "write_record", "background"):
        idx = classes.index(lbl)
        col = probs[:, idx]
        print(f"  prob[{lbl:16s}]: max={col.max():.3f} p95={np.percentile(col,95):.3f} mean={col.mean():.3f} (>0.35: {(col>0.35).sum()} wins)", flush=True)
    obs_thr = served.recognize(probs, times, classes, allowed, postprocess=served.MSTCN2_POSTPROCESS_DEFAULTS, temporal_decoder="threshold")
    pull_thr = [o for o in obs_thr if o["label"] == "pull_scale"]
    print(f"  threshold decoder pull_scale segs={len(pull_thr)}: {[(round(o['start'],1), round(o['end'],1)) for o in pull_thr]}", flush=True)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = w2.load_wave2_records()
    train_5seed_wetlab_mstcn2(records, device)
    eval_ablation(records, device)
    diagnose_user_parallelogram_876e2cf8(device)
