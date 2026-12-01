"""One-shot fresh-uploader confirmation (`confirm_v2`) for all 6 newly packaged specialist experiments:
parallelogram, hooke_spring, dna, thermodynamics, titration, microscope.
Compares Deployed Universal MS-TCN++ vs Packaged Specialist (from backend/models/*-specialist/) with frozen serving configs.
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
import temporal_viterbi_eval as tve
import train_universal_semantic_model as semantic

ANN_DIR = ROOT / "ml/annotations"
OUT_ROOT = ROOT / "output/confirm-v2-fresh-20261128"
FEAT_DIR = OUT_ROOT / "features"

SPEC_MAP = {
    "parallelogram": ROOT / "backend/models/physics-force-specialist",
    "hooke_spring": ROOT / "backend/models/physics-force-specialist",
    "dna": ROOT / "backend/models/wetlab-specialist",
    "thermodynamics": ROOT / "backend/models/wetlab-specialist",
    "titration": ROOT / "backend/models/wetlab-specialist",
    "microscope": ROOT / "backend/models/microscope-specialist",
}


def load_confirm_records() -> dict[str, list[dict[str, Any]]]:
    by_exp: dict[str, list[dict[str, Any]]] = {}
    for exp_id in SPEC_MAP:
        fp = ANN_DIR / f"_confirm_v2_{exp_id}.json"
        if not fp.is_file():
            by_exp[exp_id] = []
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        by_exp[exp_id] = list(data.get("videos") or [])
    (ANN_DIR / "confirm-v2-fresh-20261128.json").write_text(
        json.dumps({"schema_version": 1, "by_experiment": by_exp}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return by_exp


def extract_features(by_exp: dict[str, list[dict[str, Any]]], device: torch.device) -> None:
    rgb_dir = FEAT_DIR / "rgb"
    dino_dir = FEAT_DIR / "dino"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)
    flat = [(exp_id, r) for exp_id, recs in by_exp.items() for r in recs]
    for idx, (exp_id, rec) in enumerate(flat, 1):
        bvid = rec["bvid"]
        rgb_out = rgb_dir / f"{bvid}.npy"
        dino_out = dino_dir / f"{bvid}.npz"
        if rgb_out.is_file() and dino_out.is_file():
            print(f"[Confirm Feat {idx:02d}/{len(flat)}] SKIP {bvid}", flush=True)
            continue
        t0 = time.perf_counter()
        work_dir = OUT_ROOT / "_work" / bvid
        work_dir.mkdir(parents=True, exist_ok=True)
        rgb, g, h, p = served.encode_video_and_dino_single_pass(Path(rec["local_path"]), work_dir, device)
        np.save(rgb_out, rgb.astype(np.float32))
        np.savez_compressed(dino_out, **{"global": g.astype(np.float32), "hand": h.astype(np.float32), "present": p.astype(bool)})
        print(f"[Confirm Feat {idx:02d}/{len(flat)}] DONE {bvid} ({exp_id}) frames={len(rgb)} hand={float(p.mean()):.1%} in {time.perf_counter()-t0:.1f}s", flush=True)


def evaluate_exp(
    exp_id: str,
    recs: list[dict[str, Any]],
    classes: list[str],
    device: torch.device,
    base_v3,
    base_tcn,
) -> dict[str, Any]:
    if not recs:
        return {"n_videos": 0}
    proto = ev.build_protocol(exp_id)
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    spec_dir = SPEC_MAP[exp_id]
    spec_v3, _ = served.load_members(spec_dir / "universal-v3", device)
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)

    out: dict[str, Any] = {"n_videos": len(recs), "bvids": [r["bvid"] for r in recs]}
    for mode in ("universal", "packaged_specialist"):
        tot_corr = tot_win = 0
        all_gt, all_pred = [], []
        f25_tp = f25_fp = f25_fn = 0
        f50_tp = f50_fp = f50_fn = 0
        grd_hits = grd_tot = 0
        edits = []
        for rec in recs:
            bvid = rec["bvid"]
            rgb = np.load(FEAT_DIR / "rgb" / f"{bvid}.npy").astype(np.float32)
            with np.load(FEAT_DIR / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            if mode == "universal":
                p_v3, times = served.classify(rgb, base_v3, device)
                p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=served.DINO_CANDIDATE_DIR)
                p_base, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
                p_tcn = served.predict_mstcn2(rgb, g, h, p, times, base_tcn, device)
                probs = 0.50 * p_tcn + 0.50 * p_base
                obs = served.recognize(probs, times, classes, allowed, postprocess=served.MSTCN2_POSTPROCESS_DEFAULTS, temporal_decoder="threshold")
            else:
                p_v3, times = served.classify(rgb, spec_v3, device)
                p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=spec_dir / "dino-candidate")
                probs, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
                obs = served.recognize(probs, times, classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)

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
        out[mode] = {
            "window_acc": tot_corr / max(tot_win, 1),
            "macro_f1": float(np.mean(list(cls_f1.values()))),
            "grounded_step": grd_hits / max(grd_tot, 1),
            "f1@0.25": f25,
            "f1@0.50": f50,
            "edit": float(np.mean(edits)) if edits else 0.0,
            "per_class_f1": cls_f1,
        }
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp = load_confirm_records()
    total = sum(len(v) for v in by_exp.values())
    print(f"[Confirm v2] Loaded {total} fresh unique-uploader confirmation videos on {device}", flush=True)
    extract_features(by_exp, device)

    base_v3, _ = served.load_members(served.MODEL_DIR, device)
    base_tcn, _, _ = served.load_mstcn2_members(served.MSTCN2_MODEL_DIR, device)
    report: dict[str, Any] = {"by_experiment": {}}
    print("\n=== ONE-SHOT FRESH-UPLOADER CONFIRMATION (confirm_v2) ===")
    print(f"{'Experiment':15s} | {'n':>2s} | {'Mode':20s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 96)
    for exp_id, recs in by_exp.items():
        res = evaluate_exp(exp_id, recs, classes, device, base_v3, base_tcn)
        report["by_experiment"][exp_id] = res
        if res["n_videos"] == 0:
            continue
        for m in ("universal", "packaged_specialist"):
            r = res[m]
            print(f"{exp_id:15s} | {res['n_videos']:2d} | {m:20s} | {r['window_acc']:7.2%} {r['macro_f1']:7.2%} {r['grounded_step']:7.2%} {r['f1@0.25']:7.2%} {r['f1@0.50']:7.2%} {r['edit']:7.2%}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "confirm_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
