"""Strict equal-budget real-only vs real+sim blind gate for Tier-1 `enzyme`
using the Colab 1400 wet-lab Blender 3D simulation archive.

Follows the joint v1.0 maturity discipline:
  - Evaluates ONLY Tier-1 `enzyme` (keeping Tier-2 `organic`/`precipitation`/`cell` archived without tuning).
  - Trains `bio_v5` (`enzyme` + `cell`) with fixed budget across enzyme sim ratios
    (default: 0.0, 0.1, 0.2, 0.3; `cell` sim ratio fixed to 0.0) and compares on frozen
    unseen blind sets (`wave2_blind` for enzyme, `wave3_blind` for cell) with confidence,
    rejection rate, 5-seed member variance, and net-delta promotion gate.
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

import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v5 as v5
import train_wave5_sim_joint as w5sim
import train_wave6_7_v5 as w67t

DEFAULT_SIM_ROOT = Path(r"G:\我的云端硬盘\lab_sim_wave8\sim-wetlab-b3d-20261130")
FEAT_ROOT = ROOT / "output/sim-colab1400-archive/features"
OUT_ROOT = ROOT / "output/enzyme-sim-ablation-20261201"
V51_DIR = ROOT / "backend/models/universal-v5"
TARGET_EXPS = ("enzyme", "cell")


def prepare_enzyme_sim_features(sim_root: Path, feat_root: Path, max_per_exp: int) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "ml/prepare_rigid_sim_features.py"),
        "--sim-root",
        str(sim_root),
        "--feat-root",
        str(feat_root),
        "--exp",
        "enzyme",
        "--max-per-exp",
        str(max_per_exp),
    ]
    print("[EnzymeSim] Running feature prep:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-root", type=Path, default=DEFAULT_SIM_ROOT)
    ap.add_argument("--feat-root", type=Path, default=FEAT_ROOT)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--prepare-features", action="store_true")
    ap.add_argument("--max-sim", type=int, default=80, help="Max enzyme sim episodes to extract (0 = all 350).")
    ap.add_argument("--ratios", type=str, default="0.0,0.1,0.2,0.3")
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rare-boost", type=float, default=0.25)
    args = ap.parse_args()

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    ratios = [float(x.strip()) for x in args.ratios.split(",") if x.strip()]
    if 0.0 not in ratios:
        ratios = [0.0] + ratios

    if args.prepare_features:
        prepare_enzyme_sim_features(args.sim_root, args.feat_root, args.max_sim)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)

    with np.load(V51_DIR / "norm.npz", allow_pickle=False) as z:
        v51_mean, v51_std = z["mean"].astype(np.float32), z["std"].astype(np.float32)

    real_by_exp, _, _ = w67t.load_real_group(TARGET_EXPS, classes, mean=v51_mean, std=v51_std)
    sim_by_exp = w5sim.load_sim_group(
        ("enzyme",),
        classes,
        mean=v51_mean,
        std=v51_std,
        use_sim_vjepa2=False,
        sim_root=args.sim_root,
        feat_root=args.feat_root,
    )

    w2_recs = w2.load_wave2_records()
    w3_by = w3.load_wave3_records()
    blind_by_exp = {
        "enzyme": ([r for r in w2_recs if r["experiment"] == "enzyme" and r["split"] == "blind"], w2.FEAT_DIR),
        "cell": (w3_by["cell"], w3.FEAT_DIR),
    }

    report: dict[str, Any] = {
        "config": {
            "sim_root": str(args.sim_root),
            "ratios": ratios,
            "steps": args.steps,
            "lr": args.lr,
            "rare_boost": args.rare_boost,
            "enzyme_sim_loaded": len(sim_by_exp.get("enzyme", [])),
        },
        "by_ratio": {},
        "gate": {},
    }

    for ratio in ratios:
        tag = f"bio_enz_sim_{int(round(ratio * 100)):02d}"
        ratio_map = {"enzyme": ratio, "cell": 0.0}
        models = w5sim.train_5seed_real_sim(
            real_by_exp,
            sim_by_exp if ratio > 0 else {},
            TARGET_EXPS,
            len(classes),
            device,
            steps=args.steps,
            lr=args.lr,
            sim_ratio=ratio_map,
            warm_start_dir=V51_DIR,
            tag=tag,
            rare_class_boost=args.rare_boost,
        )
        m_dir = out_root / tag
        m_dir.mkdir(parents=True, exist_ok=True)
        for idx, mdl in enumerate(models):
            torch.save(mdl.state_dict(), m_dir / f"member-{idx}.pt")
        np.savez_compressed(m_dir / "norm.npz", mean=v51_mean, std=v51_std)

        r_entry: dict[str, Any] = {}
        print(f"\n=== ENZYME SIM ABLATION (ratio={ratio:.2f}) ===", flush=True)
        for exp_id in TARGET_EXPS:
            brecs, fdir = blind_by_exp[exp_id]
            res = v5.eval_v5_records(models, exp_id, brecs, fdir, classes, v51_mean, v51_std, device)
            res["member_variance"] = v5.eval_v5_member_variance(models, exp_id, brecs, fdir, classes, v51_mean, v51_std, device)
            r_entry[exp_id] = res
            mv = res["member_variance"]["macro_f1"]
            print(
                f"  {exp_id:10s} | WinAcc={res['window_acc']:6.2%} MacF1={res['macro_f1']:6.2%} "
                f"GrdStp={res['grounded_step']:6.2%} F1@.25={res['f1@0.25']:6.2%} "
                f"rej={res['reject_rate']:5.1%} std(mF1)={mv['std']:5.2%}",
                flush=True,
            )
        report["by_ratio"][f"{ratio:.2f}"] = r_entry

    # Strict blind-test promotion gate against ratio=0.0 real-only control
    base_enz = report["by_ratio"]["0.00"]["enzyme"]
    base_cell = report["by_ratio"]["0.00"]["cell"]
    best_ratio = "0.00"
    best_score = base_enz["window_acc"] + base_enz["macro_f1"]
    gate_rows: dict[str, Any] = {}
    for r_key, r_val in report["by_ratio"].items():
        if r_key == "0.00":
            continue
        enz = r_val["enzyme"]
        cell = r_val["cell"]
        d_enz_win = round(enz["window_acc"] - base_enz["window_acc"], 6)
        d_enz_f1 = round(enz["macro_f1"] - base_enz["macro_f1"], 6)
        d_cell_win = round(cell["window_acc"] - base_cell["window_acc"], 6)
        # Promote only if enzyme improves meaningfully without breaking cell (> -0.02 drop)
        promote = (d_enz_win + d_enz_f1) > 0.005 and d_cell_win >= -0.02
        gate_rows[r_key] = {
            "delta_enzyme_win_acc": d_enz_win,
            "delta_enzyme_macro_f1": d_enz_f1,
            "delta_cell_win_acc": d_cell_win,
            "promote_recommended": promote,
        }
        cand_score = enz["window_acc"] + enz["macro_f1"]
        if promote and cand_score > best_score:
            best_score = cand_score
            best_ratio = r_key

    report["gate"] = {"best_ratio": best_ratio, "comparisons": gate_rows}
    rep_path = out_root / "enzyme_sim_ablation_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved enzyme sim ablation report -> {rep_path}", flush=True)
    print(f"Gate verdict: best_ratio={best_ratio} | {json.dumps(gate_rows, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
