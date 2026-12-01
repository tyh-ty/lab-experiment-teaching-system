"""Wave 1 (physics_force: parallelogram + hooke_spring) feature extraction, 5-seed head training & blind eval."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import experiment_evaluation as ev
import predict_universal_video as served
import temporal_viterbi_eval as tve
import train_hand_context_model as hand
import train_universal_action_model as uam
import train_universal_semantic_model as semantic

ANN_DIR = ROOT / "ml/annotations"
OUT_ROOT = ROOT / "output/wave1-physics-force-20261127"
FEAT_DIR = OUT_ROOT / "features"
HEADS_DIR = OUT_ROOT / "heads"
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)

BLIND_BVIDS = {
    "parallelogram": {"BV1HJ41177To", "BV1vbzFYhEg4", "BV1XK411m7kd"},
    "hooke_spring": {"BV1D1EUzDE2g", "BV14q4y157em", "BV1va4y1c7ZB"},
}


def load_wave1_records() -> list[dict[str, Any]]:
    files = (
        ANN_DIR / "_wave1_parallelogram.json",
        ANN_DIR / "_wave1_parallelogram_b2.json",
        ANN_DIR / "_wave1_hooke_spring.json",
        ANN_DIR / "_wave1_hooke_spring_b2.json",
    )
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        exp_id = data["experiment"]
        for v in data["videos"]:
            bvid = v["bvid"]
            if bvid in seen:
                continue
            seen.add(bvid)
            split = "blind" if bvid in BLIND_BVIDS[exp_id] else "train"
            records.append({
                "bvid": bvid,
                "experiment": exp_id,
                "split": split,
                "duration_s": float(v["duration_s"]),
                "local_path": v["local_path"],
                "segments": v["segments"],
            })
    merged_path = ANN_DIR / "wave1-physics-force-20261127.json"
    merged_path.write_text(json.dumps({"schema_version": 1, "videos": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def extract_all_features(records: list[dict[str, Any]], device: torch.device) -> None:
    rgb_dir = FEAT_DIR / "rgb"
    dino_dir = FEAT_DIR / "dino"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)
    for idx, rec in enumerate(records, 1):
        bvid = rec["bvid"]
        rgb_out = rgb_dir / f"{bvid}.npy"
        dino_out = dino_dir / f"{bvid}.npz"
        if rgb_out.is_file() and dino_out.is_file():
            print(f"[Feat {idx:02d}/{len(records)}] SKIP {bvid}", flush=True)
            continue
        t0 = time.perf_counter()
        work_dir = OUT_ROOT / "_work" / bvid
        work_dir.mkdir(parents=True, exist_ok=True)
        rgb, g, h, p = served.encode_video_and_dino_single_pass(Path(rec["local_path"]), work_dir, device)
        np.save(rgb_out, rgb.astype(np.float32))
        np.savez_compressed(dino_out, **{"global": g.astype(np.float32), "hand": h.astype(np.float32), "present": p.astype(bool)})
        dt = time.perf_counter() - t0
        print(f"[Feat {idx:02d}/{len(records)}] DONE {bvid} ({rec['experiment']}/{rec['split']}) frames={len(rgb)} hand={float(p.mean()):.1%} in {dt:.1f}s", flush=True)


def build_wave1_video_dicts(records: list[dict[str, Any]], classes: list[str], split_filter: str) -> list[dict[str, Any]]:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    videos: list[dict[str, Any]] = []
    for rec in records:
        if rec["split"] != split_filter:
            continue
        bvid = rec["bvid"]
        rgb = np.load(FEAT_DIR / "rgb" / f"{bvid}.npy").astype(np.float32)
        times = served.window_times(len(rgb))
        if len(times) == 0:
            continue
        y = np.full(len(times), cls_to_idx["background"], dtype=np.int64)
        for s, e, lbl in rec["segments"]:
            if lbl not in cls_to_idx:
                continue
            mask = (times >= float(s)) & (times < float(e))
            y[mask] = cls_to_idx[lbl]
        videos.append({
            "id": bvid,
            "name": bvid,
            "rgb": rgb,
            "times": times,
            "labels": y,
            "source": f"wave1_{rec['experiment']}",
            "experiment": rec["experiment"],
        })
    return videos


def train_physics_force_heads(records: list[dict[str, Any]], device: torch.device) -> list[str]:
    """Train 5-seed RGB/DINO/DINO-hand heads combining frozen 74 base videos + new Wave 1 physics_force train videos."""
    import train_universal_electricity_round as elec_round

    classes = list(semantic.ACTIONS)
    v3_out = HEADS_DIR / "universal-v3"
    dino_out = HEADS_DIR / "dino-candidate"
    if (v3_out / "member-4.safetensors").is_file() and (dino_out / "dinohand-member-4.safetensors").is_file():
        print("[Train] SKIP 5-seed heads already exist", flush=True)
        return classes

    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        ann_train, _, pend_train, _ = elec_round.load_frozen_dataset(backbone, device)
    finally:
        backbone.release()

    frozen_train = ann_train + pend_train
    w1_train = build_wave1_video_dicts(records, classes, split_filter="train")
    print(f"[Train] frozen_base={len(frozen_train)} wave1_train={len(w1_train)} classes={len(classes)}", flush=True)

    inputs = elec_round.DinoInputs()
    inputs.add_many(frozen_train, elec_round.FROZEN_DINO_FEATURES)
    inputs.add_many(w1_train, FEAT_DIR / "dino")

    train_all = frozen_train + w1_train
    elec_round.train_after_models(
        train_all,
        inputs,
        device,
        seeds_count=5,
        output_dir=OUT_ROOT,
        save_model_subdir="heads",
    )
    return classes


def eval_blind(records: list[dict[str, Any]], classes: list[str], device: torch.device) -> dict[str, Any]:
    # Load baseline (deployed universal v3 + dino + mstcn2)
    base_v3, base_actions = served.load_members(served.MODEL_DIR, device)
    base_tcn, _, _ = served.load_mstcn2_members(served.MSTCN2_MODEL_DIR, device)
    # Load new Wave 1 physics_force 5-seed heads
    w1_v3, w1_actions = served.load_members(HEADS_DIR / "universal-v3", device)
    assert base_actions == w1_actions == classes

    report: dict[str, Any] = {"by_experiment": {}}
    for exp_id in ("parallelogram", "hooke_spring"):
        proto = ev.build_protocol(exp_id)
        allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
        blind_recs = [r for r in records if r["experiment"] == exp_id and r["split"] == "blind"]
        exp_res: dict[str, Any] = {}

        for mode_name in ("before_deployed_universal", "after_wave1_heads_thr", "after_wave1_heads_viterbi"):
            per_vid = []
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

                if mode_name == "before_deployed_universal":
                    p_v3, times = served.classify(rgb, base_v3, device)
                    p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=served.DINO_CANDIDATE_DIR)
                    p_base, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
                    p_tcn = served.predict_mstcn2(rgb, g, h, p, times, base_tcn, device)
                    probs = 0.50 * p_tcn + 0.50 * p_base
                    obs = served.recognize(probs, times, classes, allowed, postprocess=served.MSTCN2_POSTPROCESS_DEFAULTS, temporal_decoder="threshold")
                else:
                    p_v3, times = served.classify(rgb, w1_v3, device)
                    p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=HEADS_DIR / "dino-candidate")
                    probs, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
                    if mode_name == "after_wave1_heads_viterbi":
                        vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
                        obs = served.recognize(probs, times, classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
                    else:
                        obs = served.recognize(probs, times, classes, allowed, postprocess=served.MSTCN2_POSTPROCESS_DEFAULTS, temporal_decoder="threshold")

                gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
                pred_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]

                # Window grid accuracy at 0.5s
                gt_lbls = []
                pr_lbls = []
                for t in times:
                    gl = "background"
                    for s in gt_segs:
                        if s["start"] <= t < s["end"]:
                            gl = s["label"]
                            break
                    pl = "background"
                    for s in pred_segs:
                        if s["start"] <= t < s["end"]:
                            pl = s["label"]
                            break
                    gt_lbls.append(gl)
                    pr_lbls.append(pl)
                corr = sum(a == b for a, b in zip(gt_lbls, pr_lbls))
                tot_correct += corr
                tot_win += len(times)
                all_gt.extend(gt_lbls)
                all_pred.extend(pr_lbls)

                f1s = tve.segment_f1_at_tiou(pred_segs, gt_segs, thresholds=(0.25, 0.50))
                f25_tp += f1s[0.25]["tp"]; f25_fp += f1s[0.25]["fp"]; f25_fn += f1s[0.25]["fn"]
                f50_tp += f1s[0.50]["tp"]; f50_fp += f1s[0.50]["fp"]; f50_fn += f1s[0.50]["fn"]
                ed = tve.edit_score(pred_segs, gt_segs)
                edits.append(ed)
                sm = tve.time_grounded_step_metrics(pred_segs, gt_segs, proto)
                grd_hits += sm["grounded"]["hit"] + sm["grounded"]["reject"]
                grd_tot += len(proto["steps"])
                per_vid.append({
                    "bvid": bvid,
                    "window_acc": corr / max(len(times), 1),
                    "f1@0.25": f1s[0.25]["f1"],
                    "f1@0.50": f1s[0.50]["f1"],
                    "edit": ed,
                    "grounded_step": sm["grounded"]["agreement"],
                })

            # Per-class F1
            target_lbls = sorted(set(allowed) | {"background"})
            cls_f1 = {}
            for lbl in target_lbls:
                tp = sum(a == lbl and b == lbl for a, b in zip(all_gt, all_pred))
                fp = sum(a != lbl and b == lbl for a, b in zip(all_gt, all_pred))
                fn = sum(a == lbl and b != lbl for a, b in zip(all_gt, all_pred))
                cls_f1[lbl] = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

            f25 = (2 * f25_tp) / (2 * f25_tp + f25_fp + f25_fn) if (2 * f25_tp + f25_fp + f25_fn) else 0.0
            f50 = (2 * f50_tp) / (2 * f50_tp + f50_fp + f50_fn) if (2 * f50_tp + f50_fp + f50_fn) else 0.0
            exp_res[mode_name] = {
                "window_acc": tot_correct / max(tot_win, 1),
                "macro_f1": float(np.mean(list(cls_f1.values()))),
                "grounded_step": grd_hits / max(grd_tot, 1),
                "f1@0.25": f25,
                "f1@0.50": f50,
                "edit": float(np.mean(edits)) if edits else 0.0,
                "per_class_f1": cls_f1,
                "per_video": per_vid,
            }
        report["by_experiment"][exp_id] = exp_res

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "wave1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for exp_id, res in report["by_experiment"].items():
        key_cls = "pull_scale" if exp_id == "parallelogram" else "hang_weight"
        print(f"\n=== BLIND TEST :: {exp_id.upper()} (3 brand-new unseen videos) ===")
        print(f"{'Mode':28s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s} | {key_cls:>11s}")
        print("-" * 92)
        for m, row in res.items():
            print(f"{m:28s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%} | {row['per_class_f1'].get(key_cls,0):11.2%}")
    return report


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_wave1_records()
    print(f"[Wave1] Loaded {len(records)} verified real videos on {device}", flush=True)
    extract_all_features(records, device)
    classes = train_physics_force_heads(records, device)
    eval_blind(records, classes, device)


if __name__ == "__main__":
    main()
