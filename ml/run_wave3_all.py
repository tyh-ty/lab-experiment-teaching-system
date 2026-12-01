"""Wave 3A & 3C:
1. Extract single-pass GPU features for all 22 verified Wave 3 videos (hooke_spring +3, organic 9, microscope 7, cell 2, optics 1).
2. Wave 3C: Retrain physics_force 5-seed heads with doubled hooke_spring train set (3 -> 6) and compare vs Wave 1 on the 6 blind videos.
3. Wave 3A-organic: Test organic in shared wetlab pool (74 base + 24 Wave 2 + 7 organic train) on 2 unseen organic blind videos + 12 Wave 2 regression benchmark.
4. Wave 3A-microscope/cell/optics: Multi-uploader deployed universal baseline on microscope(7)/cell(2)/optics(1) + 5-seed microscope specialist (5 train / 2 blind).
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
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import temporal_viterbi_eval as tve
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic

ANN_DIR = ROOT / "ml/annotations"
OUT_ROOT = ROOT / "output/wave3-expand-20261127"
FEAT_DIR = OUT_ROOT / "features"


def load_wave3_records() -> dict[str, list[dict[str, Any]]]:
    by_exp: dict[str, list[dict[str, Any]]] = {}
    for exp_id in ("hooke_spring", "organic", "microscope", "cell", "optics"):
        fp = ANN_DIR / f"_wave3_{exp_id}.json"
        data = json.loads(fp.read_text(encoding="utf-8"))
        recs = []
        for idx, v in enumerate(data["videos"]):
            if exp_id == "hooke_spring":
                split = "train"  # all 3 new hooke_spring expand the Wave 1 train pool; blind stays frozen Wave 1 blind
            elif exp_id in ("organic", "microscope"):
                split = "blind" if idx < 2 else "train"
            else:
                split = "eval"  # multi-uploader baseline evaluation for cell & optics
            recs.append({
                "bvid": str(v["bvid"]).strip(),
                "uploader": str(v.get("uploader") or "").strip(),
                "experiment": exp_id,
                "split": split,
                "duration_s": float(v["duration_s"]),
                "local_path": str(v["local_path"]),
                "segments": v["segments"],
            })
        by_exp[exp_id] = recs
    (ANN_DIR / "wave3-expand-20261127.json").write_text(
        json.dumps({"schema_version": 1, "by_experiment": by_exp}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return by_exp


def extract_all_wave3(by_exp: dict[str, list[dict[str, Any]]], device: torch.device) -> None:
    rgb_dir = FEAT_DIR / "rgb"
    dino_dir = FEAT_DIR / "dino"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)
    flat = [r for recs in by_exp.values() for r in recs]
    for idx, rec in enumerate(flat, 1):
        bvid = rec["bvid"]
        rgb_out = rgb_dir / f"{bvid}.npy"
        dino_out = dino_dir / f"{bvid}.npz"
        if rgb_out.is_file() and dino_out.is_file():
            print(f"[W3 Feat {idx:02d}/{len(flat)}] SKIP {bvid}", flush=True)
            continue
        t0 = time.perf_counter()
        work_dir = OUT_ROOT / "_work" / bvid
        work_dir.mkdir(parents=True, exist_ok=True)
        rgb, g, h, p = served.encode_video_and_dino_single_pass(Path(rec["local_path"]), work_dir, device)
        np.save(rgb_out, rgb.astype(np.float32))
        np.savez_compressed(dino_out, **{"global": g.astype(np.float32), "hand": h.astype(np.float32), "present": p.astype(bool)})
        print(f"[W3 Feat {idx:02d}/{len(flat)}] DONE {bvid} ({rec['experiment']}/{rec['split']}) frames={len(rgb)} hand={float(p.mean()):.1%} in {time.perf_counter()-t0:.1f}s", flush=True)


def _make_video_dicts(recs: list[dict[str, Any]], feat_dir: Path, classes: list[str], source_prefix: str) -> list[dict[str, Any]]:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    out = []
    for rec in recs:
        bvid = rec["bvid"]
        rgb = np.load(feat_dir / "rgb" / f"{bvid}.npy").astype(np.float32)
        times = served.window_times(len(rgb))
        if len(times) == 0:
            continue
        y = np.full(len(times), cls_to_idx["background"], dtype=np.int64)
        for s, e, lbl in rec["segments"]:
            if lbl in cls_to_idx:
                y[(times >= float(s)) & (times < float(e))] = cls_to_idx[lbl]
        out.append({
            "id": bvid,
            "name": bvid,
            "rgb": rgb,
            "times": times,
            "labels": y,
            "source": f"{source_prefix}_{rec['experiment']}",
            "experiment": rec["experiment"],
        })
    return out


def _eval_group(
    recs: list[dict[str, Any]],
    feat_dir: Path,
    exp_id: str,
    classes: list[str],
    device: torch.device,
    *,
    heads_dir: Path | None = None,
    use_universal_mstcn: bool = False,
    decoder: str = "viterbi",
) -> dict[str, Any]:
    proto = ev.build_protocol(exp_id)
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    if use_universal_mstcn:
        v3_m, _ = served.load_members(served.MODEL_DIR, device)
        tcn_m, _, _ = served.load_mstcn2_members(served.MSTCN2_MODEL_DIR, device)
        dino_dir = served.DINO_CANDIDATE_DIR
    else:
        assert heads_dir is not None
        v3_m, _ = served.load_members(heads_dir / "universal-v3", device)
        tcn_m = None
        dino_dir = heads_dir / "dino-candidate"

    tot_corr = tot_win = 0
    all_gt, all_pred = [], []
    f25_tp = f25_fp = f25_fn = 0
    f50_tp = f50_fp = f50_fn = 0
    grd_hits = grd_tot = 0
    edits = []
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)

    for rec in recs:
        bvid = rec["bvid"]
        rgb = np.load(feat_dir / "rgb" / f"{bvid}.npy").astype(np.float32)
        with np.load(feat_dir / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        p_v3, times = served.classify(rgb, v3_m, device)
        p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=dino_dir)
        p_base, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
        if use_universal_mstcn and tcn_m is not None:
            p_tcn = served.predict_mstcn2(rgb, g, h, p, times, tcn_m, device)
            probs = 0.50 * p_tcn + 0.50 * p_base
            obs = served.recognize(probs, times, classes, allowed, postprocess=served.MSTCN2_POSTPROCESS_DEFAULTS, temporal_decoder="threshold")
        else:
            if decoder == "viterbi":
                obs = served.recognize(p_base, times, classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
            else:
                obs = served.recognize(p_base, times, classes, allowed, postprocess=served.MSTCN2_POSTPROCESS_DEFAULTS, temporal_decoder="threshold")

        gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
        pred_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]
        gt_lbls = [next((s["label"] for s in gt_segs if s["start"] <= t < s["end"]), "background") for t in times]
        pr_lbls = [next((s["label"] for s in pred_segs if s["start"] <= t < s["end"]), "background") for t in times]
        tot_corr += sum(a == b for a, b in zip(gt_lbls, pr_lbls))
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
    return {
        "n_videos": len(recs),
        "window_acc": tot_corr / max(tot_win, 1),
        "macro_f1": float(np.mean(list(cls_f1.values()))),
        "grounded_step": grd_hits / max(grd_tot, 1),
        "f1@0.25": f25,
        "f1@0.50": f50,
        "edit": float(np.mean(edits)) if edits else 0.0,
        "per_class_f1": cls_f1,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp = load_wave3_records()
    total_vids = sum(len(v) for v in by_exp.values())
    print(f"[Wave3] Loaded {total_vids} verified real videos on {device}", flush=True)
    extract_all_wave3(by_exp, device)

    # Load 74 frozen base videos once
    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        ann_train, _, pend_train, _ = elec_round.load_frozen_dataset(backbone, device)
    finally:
        backbone.release()
    frozen_train = ann_train + pend_train

    report: dict[str, Any] = {}

    # === 1. Wave 3C: physics_force v2 (hooke_spring train 3 -> 6) ===
    pf_v2_dir = OUT_ROOT / "physics_force_v2_heads"
    w1_recs = w1.load_wave1_records()
    w1_train_dicts = _make_video_dicts([r for r in w1_recs if r["split"] == "train"], w1.FEAT_DIR, classes, "wave1")
    w3_hooke_dicts = _make_video_dicts(by_exp["hooke_spring"], FEAT_DIR, classes, "wave3")
    if not ((pf_v2_dir / "universal-v3/member-4.safetensors").is_file() and (pf_v2_dir / "dino-candidate/dinohand-member-4.safetensors").is_file()):
        inp = elec_round.DinoInputs()
        inp.add_many(frozen_train, elec_round.FROZEN_DINO_FEATURES)
        inp.add_many(w1_train_dicts, w1.FEAT_DIR / "dino")
        inp.add_many(w3_hooke_dicts, FEAT_DIR / "dino")
        elec_round.train_after_models(frozen_train + w1_train_dicts + w3_hooke_dicts, inp, device, seeds_count=5, output_dir=OUT_ROOT, save_model_subdir="physics_force_v2_heads")
    report["wave3c_physics_force_v2"] = {}
    for exp_id in ("hooke_spring", "parallelogram"):
        blind = [r for r in w1_recs if r["experiment"] == exp_id and r["split"] == "blind"]
        report["wave3c_physics_force_v2"][exp_id] = {
            "wave1_thr": _eval_group(blind, w1.FEAT_DIR, exp_id, classes, device, heads_dir=w1.HEADS_DIR, decoder="threshold"),
            "wave1_vit": _eval_group(blind, w1.FEAT_DIR, exp_id, classes, device, heads_dir=w1.HEADS_DIR, decoder="viterbi"),
            "wave3c_thr": _eval_group(blind, w1.FEAT_DIR, exp_id, classes, device, heads_dir=pf_v2_dir, decoder="threshold"),
            "wave3c_vit": _eval_group(blind, w1.FEAT_DIR, exp_id, classes, device, heads_dir=pf_v2_dir, decoder="viterbi"),
        }

    # === 2. Wave 3A-organic: wetlab + organic (74 base + 24 Wave 2 + 7 organic) ===
    wl_org_dir = OUT_ROOT / "wetlab_plus_organic_heads"
    w2_recs = w2.load_wave2_records()
    w2_train_dicts = _make_video_dicts([r for r in w2_recs if r["split"] == "train"], w2.FEAT_DIR, classes, "wave2")
    org_train_dicts = _make_video_dicts([r for r in by_exp["organic"] if r["split"] == "train"], FEAT_DIR, classes, "wave3")
    if not ((wl_org_dir / "universal-v3/member-4.safetensors").is_file() and (wl_org_dir / "dino-candidate/dinohand-member-4.safetensors").is_file()):
        inp = elec_round.DinoInputs()
        inp.add_many(frozen_train, elec_round.FROZEN_DINO_FEATURES)
        inp.add_many(w2_train_dicts, w2.FEAT_DIR / "dino")
        inp.add_many(org_train_dicts, FEAT_DIR / "dino")
        elec_round.train_after_models(frozen_train + w2_train_dicts + org_train_dicts, inp, device, seeds_count=5, output_dir=OUT_ROOT, save_model_subdir="wetlab_plus_organic_heads")
    org_blind = [r for r in by_exp["organic"] if r["split"] == "blind"]
    report["wave3a_organic"] = {
        "organic_blind_before_universal": _eval_group(org_blind, FEAT_DIR, "organic", classes, device, use_universal_mstcn=True),
        "organic_blind_wave2_only_vit": _eval_group(org_blind, FEAT_DIR, "organic", classes, device, heads_dir=w2.HEADS_DIR, decoder="viterbi"),
        "organic_blind_wetlab_plus_org_thr": _eval_group(org_blind, FEAT_DIR, "organic", classes, device, heads_dir=wl_org_dir, decoder="threshold"),
        "organic_blind_wetlab_plus_org_vit": _eval_group(org_blind, FEAT_DIR, "organic", classes, device, heads_dir=wl_org_dir, decoder="viterbi"),
        "wetlab_regression_check": {
            exp_id: _eval_group([r for r in w2_recs if r["experiment"] == exp_id and r["split"] == "blind"], w2.FEAT_DIR, exp_id, classes, device, heads_dir=wl_org_dir, decoder="viterbi")
            for exp_id in ("dna", "thermodynamics", "titration")
        },
    }

    # === 3. Wave 3A-microscope/cell/optics: multi-uploader baseline + microscope specialist ===
    mic_dir = OUT_ROOT / "microscope_heads"
    mic_train_dicts = _make_video_dicts([r for r in by_exp["microscope"] if r["split"] == "train"], FEAT_DIR, classes, "wave3")
    if not ((mic_dir / "universal-v3/member-4.safetensors").is_file() and (mic_dir / "dino-candidate/dinohand-member-4.safetensors").is_file()):
        inp = elec_round.DinoInputs()
        inp.add_many(frozen_train, elec_round.FROZEN_DINO_FEATURES)
        inp.add_many(mic_train_dicts, FEAT_DIR / "dino")
        elec_round.train_after_models(frozen_train + mic_train_dicts, inp, device, seeds_count=5, output_dir=OUT_ROOT, save_model_subdir="microscope_heads")
    mic_blind = [r for r in by_exp["microscope"] if r["split"] == "blind"]
    report["wave3a_micro_cell_optics"] = {
        "microscope_all7_universal": _eval_group(by_exp["microscope"], FEAT_DIR, "microscope", classes, device, use_universal_mstcn=True),
        "microscope_blind2_before_universal": _eval_group(mic_blind, FEAT_DIR, "microscope", classes, device, use_universal_mstcn=True),
        "microscope_blind2_after_thr": _eval_group(mic_blind, FEAT_DIR, "microscope", classes, device, heads_dir=mic_dir, decoder="threshold"),
        "microscope_blind2_after_vit": _eval_group(mic_blind, FEAT_DIR, "microscope", classes, device, heads_dir=mic_dir, decoder="viterbi"),
        "cell_eval2_universal": _eval_group(by_exp["cell"], FEAT_DIR, "cell", classes, device, use_universal_mstcn=True),
        "optics_eval1_universal": _eval_group(by_exp["optics"], FEAT_DIR, "optics", classes, device, use_universal_mstcn=True),
    }

    (OUT_ROOT / "wave3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact summary tables
    print("\n=== WAVE 3C: HOOKE_SPRING & PARALLELOGRAM (3->6 hooke train) ===")
    for exp_id, modes in report["wave3c_physics_force_v2"].items():
        key = "hang_weight" if exp_id == "hooke_spring" else "pull_scale"
        for m, r in modes.items():
            print(f"{exp_id:14s} | {m:12s} | WinAcc={r['window_acc']:6.2%} MacF1={r['macro_f1']:6.2%} GrdStp={r['grounded_step']:6.2%} F1@.25={r['f1@0.25']:6.2%} F1@.50={r['f1@0.50']:6.2%} Edit={r['edit']:6.2%} | {key}={r['per_class_f1'].get(key,0):6.2%}")

    print("\n=== WAVE 3A: ORGANIC + WETLAB REGRESSION ===")
    for k in ("organic_blind_before_universal", "organic_blind_wave2_only_vit", "organic_blind_wetlab_plus_org_thr", "organic_blind_wetlab_plus_org_vit"):
        r = report["wave3a_organic"][k]
        print(f"{k:34s} | WinAcc={r['window_acc']:6.2%} MacF1={r['macro_f1']:6.2%} GrdStp={r['grounded_step']:6.2%} F1@.25={r['f1@0.25']:6.2%} F1@.50={r['f1@0.50']:6.2%} Edit={r['edit']:6.2%}")
    for exp_id, r in report["wave3a_organic"]["wetlab_regression_check"].items():
        print(f"wetlab_reg_{exp_id:23s} | WinAcc={r['window_acc']:6.2%} MacF1={r['macro_f1']:6.2%} GrdStp={r['grounded_step']:6.2%} F1@.25={r['f1@0.25']:6.2%} F1@.50={r['f1@0.50']:6.2%} Edit={r['edit']:6.2%}")

    print("\n=== WAVE 3A: MICROSCOPE / CELL / OPTICS ===")
    for k, r in report["wave3a_micro_cell_optics"].items():
        print(f"{k:34s} | n={r['n_videos']} WinAcc={r['window_acc']:6.2%} MacF1={r['macro_f1']:6.2%} GrdStp={r['grounded_step']:6.2%} F1@.25={r['f1@0.25']:6.2%} F1@.50={r['f1@0.50']:6.2%} Edit={r['edit']:6.2%}")


if __name__ == "__main__":
    main()
