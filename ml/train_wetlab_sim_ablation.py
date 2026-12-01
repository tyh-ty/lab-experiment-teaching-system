"""Strict real-only vs real+sim ablation for local wet-lab Blender 3D simulations
(dna, thermodynamics, titration under datasets/sim-wetlab-b3d-20261130/).

Supports:
  1. Optional feature extraction (--prepare-features) reusing prepare_rigid_sim_features.py
     (RGB + DINOv2 + exact GT hand_boxes.json, optional --extract-vjepa2).
  2. Equal-budget warm-start sweep over sim ratios (default: 0.0, 0.1, 0.2, 0.3)
     comparing against real-only (ratio=0.0) on confirm_v2 and wave2_blind with
     confidence/reject-rate metrics, 5-seed member variance, and blind-test gate.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import run_confirm_v2 as confirm_v2
import run_wave2_wetlab as w2
import train_universal_semantic_model as semantic
import train_universal_v5 as v5
import train_wave5_sim_joint as w5sim
import train_wetlab_v5_wave4 as wetlab_w4

SIM_ROOT = ROOT / "datasets/sim-wetlab-b3d-20261130"
FEAT_ROOT = ROOT / "output/sim-wetlab-b3d-20261130/features"
OUT_ROOT = ROOT / "output/wetlab-sim-ablation-20261201"
V51_DIR = ROOT / "backend/models/universal-v5"
TARGET_EXPS = ("thermodynamics", "titration", "dna")


def prepare_wetlab_sim_features(exps: tuple[str, ...], max_per_exp: int, extract_vjepa2: bool) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "ml/prepare_rigid_sim_features.py"),
        "--sim-root",
        str(SIM_ROOT),
        "--feat-root",
        str(FEAT_ROOT),
        "--exp",
        ",".join(exps),
        "--max-per-exp",
        str(max_per_exp),
    ]
    if extract_vjepa2:
        cmd.append("--extract-vjepa2")
    print("[WetlabSim] Running feature prep:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare-features", action="store_true", help="Extract RGB+DINO+Hand features for wetlab sim first.")
    ap.add_argument("--max-sim-per-exp", type=int, default=0, help="Max sim videos per exp to extract (0 = all).")
    ap.add_argument("--extract-vjepa2", action="store_true", help="Also extract V-JEPA2 features when preparing.")
    ap.add_argument("--use-sim-vjepa2", action="store_true", help="Use extracted V-JEPA2 features for sim instead of zeroing.")
    ap.add_argument("--ratios", type=str, default="0.0,0.1,0.2,0.3", help="Comma-separated sim ratios to sweep.")
    ap.add_argument("--steps", type=int, default=500, help="Fixed training budget (steps) across all ratios.")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rare-boost", type=float, default=0.25)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    ratios = [float(x.strip()) for x in args.ratios.split(",") if x.strip()]
    if 0.0 not in ratios:
        ratios = [0.0] + ratios

    if args.prepare_features:
        prepare_wetlab_sim_features(TARGET_EXPS, args.max_sim_per_exp, args.extract_vjepa2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    bg_idx = classes.index("background")

    with np.load(V51_DIR / "norm.npz", allow_pickle=False) as z:
        v51_mean, v51_std = z["mean"].astype(np.float32), z["std"].astype(np.float32)

    real_by_exp, _, _ = wetlab_w4.load_wetlab_63_data(classes, mean=v51_mean, std=v51_std)
    sim_by_exp = w5sim.load_sim_group(
        TARGET_EXPS,
        classes,
        mean=v51_mean,
        std=v51_std,
        use_sim_vjepa2=args.use_sim_vjepa2,
        sim_root=SIM_ROOT,
        feat_root=FEAT_ROOT,
    )

    c2_recs = confirm_v2.load_confirm_records()
    w2_recs = w2.load_wave2_records()
    w2_blind = {
        exp_id: [r for r in w2_recs if r["experiment"] == exp_id and r["split"] == "blind"]
        for exp_id in TARGET_EXPS
    }

    report: dict[str, Any] = {
        "config": {
            "exps": list(TARGET_EXPS),
            "ratios": ratios,
            "steps": args.steps,
            "lr": args.lr,
            "rare_boost": args.rare_boost,
            "use_sim_vjepa2": args.use_sim_vjepa2,
            "sim_counts": {e: len(sim_by_exp.get(e, [])) for e in TARGET_EXPS},
        },
        "by_ratio": {},
        "gate": {},
    }

    for ratio in ratios:
        r_key = f"sim_{int(round(ratio * 100)):02d}"
        models = w5sim.train_5seed_real_sim(
            real_by_exp,
            sim_by_exp if ratio > 0.0 else {},
            TARGET_EXPS,
            len(classes),
            device,
            steps=args.steps,
            lr=args.lr,
            sim_ratio=ratio,
            warm_start_dir=V51_DIR,
            tag=f"wetlab_{r_key}",
            rare_class_boost=args.rare_boost,
            bg_idx=bg_idx,
        )
        r_dir = out_root / r_key
        r_dir.mkdir(parents=True, exist_ok=True)
        for idx, mdl in enumerate(models):
            torch.save(mdl.state_dict(), r_dir / f"member-{idx}.pt")
        np.savez_compressed(r_dir / "norm.npz", mean=v51_mean, std=v51_std)

        c2_eval: dict[str, Any] = {}
        w2_eval: dict[str, Any] = {}
        print(f"\n=== WETLAB ABLATION ({r_key}, ratio={ratio:.2f}) ===")
        for exp_id in TARGET_EXPS:
            rc2 = v5.eval_v5_records(models, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, v51_mean, v51_std, device)
            rc2["member_variance"] = v5.eval_v5_member_variance(models, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, v51_mean, v51_std, device)
            c2_eval[exp_id] = rc2

            rw2 = v5.eval_v5_records(models, exp_id, w2_blind[exp_id], w2.FEAT_DIR, classes, v51_mean, v51_std, device)
            rw2["member_variance"] = v5.eval_v5_member_variance(models, exp_id, w2_blind[exp_id], w2.FEAT_DIR, classes, v51_mean, v51_std, device)
            w2_eval[exp_id] = rw2
            print(
                f"  {exp_id:15s} | confirm_v2 WinAcc={rc2['window_acc']:6.2%} MacF1={rc2['macro_f1']:6.2%} "
                f"(std={rc2['member_variance']['macro_f1']['std']:5.2%}, rej={rc2['reject_rate']:4.1%}) "
                f"| wave2_blind WinAcc={rw2['window_acc']:6.2%} MacF1={rw2['macro_f1']:6.2%}"
            )
        report["by_ratio"][r_key] = {"ratio": ratio, "confirm_v2": c2_eval, "wave2_blind": w2_eval}

    base = report["by_ratio"]["sim_00"]
    for exp_id in TARGET_EXPS:
        best_key = "sim_00"
        best_delta = 0.0
        per_ratio_delta: dict[str, Any] = {}
        for r_key, row in report["by_ratio"].items():
            if r_key == "sim_00":
                continue
            d_c2 = row["confirm_v2"][exp_id]["macro_f1"] - base["confirm_v2"][exp_id]["macro_f1"]
            d_w2 = row["wave2_blind"][exp_id]["macro_f1"] - base["wave2_blind"][exp_id]["macro_f1"]
            d_mean = 0.5 * (d_c2 + d_w2)
            per_ratio_delta[r_key] = {
                "confirm_v2_delta_macro_f1": round(d_c2, 4),
                "wave2_blind_delta_macro_f1": round(d_w2, 4),
                "mean_delta_macro_f1": round(d_mean, 4),
            }
            if d_mean > best_delta and d_c2 >= -0.01:
                best_delta = d_mean
                best_key = r_key
        report["gate"][exp_id] = {
            "best_ratio_key": best_key,
            "best_mean_delta_macro_f1": round(best_delta, 4),
            "promote_recommended": bool(best_key != "sim_00" and best_delta > 0.0),
            "deltas": per_ratio_delta,
        }

    rep_path = out_root / "wetlab_sim_ablation_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved wetlab sim ablation report to {rep_path}", flush=True)


if __name__ == "__main__":
    main()
