"""Train Wave 6 & Wave 7 4-branch + 0.5 Hz V-JEPA 2 v5 specialists (zero cross-domain interference):
  1. optics_v5:   optics (real + 200 Blender 3D sim, WarmFT vs Scratch) -> eval on wave3 optics blind
  2. chem_v5:     redox + organic + precipitation (real Wave2/3 + Wave7, WarmFT vs Scratch) -> eval on wave2/3 blind
  3. bio_v5:      enzyme + cell (real Wave2/3 + Wave7, WarmFT vs Scratch) -> eval on wave2/3 blind
Compares side-by-side against deployed Universal v5.1 on every experiment's frozen unseen blind set.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import prepare_wave4_features as w4
import prepare_wave6_7_features as w67
import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import train_universal_v5 as v5
import train_wave5_sim_joint as w5sim
import train_wave5_v5 as w5t

OUT_ROOT = ROOT / "output/wave6-7-v5-specialists-20261130"
V51_DIR = ROOT / "backend/models/universal-v5"
V51_REPORT = ROOT / "output/universal-v5.1-20261129/universal_v5_report.json"


def load_real_group(
    exps: tuple[str, ...],
    classes: list[str],
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
):
    heldout_ids, _ = w4.collect_heldout_ids_and_uploaders()
    raw_groups: list[tuple[list[dict[str, Any]], Path]] = []

    w2_recs = w2.load_wave2_records()
    w2_exps = [e for e in exps if e in ("redox", "precipitation", "enzyme")]
    if w2_exps:
        raw_groups.append((
            w3._make_video_dicts([r for r in w2_recs if r["split"] == "train" and r["experiment"] in w2_exps], w2.FEAT_DIR, classes, "wave2"),
            w2.FEAT_DIR / "dino",
        ))

    w3_by = w3.load_wave3_records()
    if "organic" in exps:
        raw_groups.append((
            w3._make_video_dicts([r for r in w3_by["organic"] if r["split"] == "train"], w3.FEAT_DIR, classes, "wave3"),
            w3.FEAT_DIR / "dino",
        ))

    w67_train = w3._make_video_dicts(w67.load_wave67_records(exps), w67.FEAT_DIR, classes, "wave67")
    raw_groups.append((w67_train, w67.FEAT_DIR / "dino"))

    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    for group, dino_dir in raw_groups:
        for v in group:
            vid = str(v["id"])
            if vid in heldout_ids:
                raise RuntimeError(f"LEAKAGE DETECTED: {vid}")
            if vid in seen:
                continue
            seen.add(vid)
            exp_id = str(v["experiment"])
            with np.load(dino_dir / f"{vid}.npz", allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            win_f, _, src_tag = v5.build_v5_window_features(vid, v["rgb"], g, h, p, v["times"])
            y = np.asarray(v["labels"], dtype=np.int64)
            mask = v4._allowed_mask_vec(exp_id, classes)
            y_train = np.where(mask[y] > 0, y, -100).astype(np.int64)
            by_exp[exp_id].append({"id": vid, "experiment": exp_id, "x": win_f, "y": y_train, "mask": mask, "vj_src": src_tag})

    if mean is None or std is None:
        mean, std = w5t._compute_balanced_norm(by_exp)

    for items in by_exp.values():
        for it in items:
            it["x"] = ((it["x"] - mean) / std).astype(np.float32)
            no_vj = it["x"][:, 13569] <= 0.5
            if no_vj.any():
                it["x"][no_vj, 11521:13569] = 0.0

    counts = {k: len(by_exp[k]) for k in exps}
    print(f"[Wave6/7 Real {exps}] Loaded {sum(counts.values())} real videos | {counts}", flush=True)
    return by_exp, mean, std


def run_specialist_group(
    group_name: str,
    exps: tuple[str, ...],
    classes: list[str],
    device: torch.device,
    v51_mean: np.ndarray,
    v51_std: np.ndarray,
    v51_extra: dict[str, Any],
    blind_by_exp: dict[str, tuple[list[dict[str, Any]], Path]],
    *,
    use_sim: bool = False,
    sim_ratio: float = 0.35,
) -> dict[str, Any]:
    g_root = OUT_ROOT / group_name
    g_root.mkdir(parents=True, exist_ok=True)

    # Mode A: Warm-start FT from Universal v5.1
    real_a, _, _ = load_real_group(exps, classes, mean=v51_mean, std=v51_std)
    sim_a = w5sim.load_sim_group(exps, classes, mean=v51_mean, std=v51_std) if use_sim else {}
    models_a = w5sim.train_5seed_real_sim(
        real_a, sim_a, exps, len(classes), device,
        steps=500 if use_sim else 400, lr=1e-4, sim_ratio=sim_ratio if use_sim else 0.0,
        warm_start_dir=V51_DIR, tag=f"{group_name}_WarmFT",
    )
    dir_a = g_root / "mode_a_warm_ft"
    dir_a.mkdir(parents=True, exist_ok=True)
    for idx, mdl in enumerate(models_a):
        torch.save(mdl.state_dict(), dir_a / f"member-{idx}.pt")
    np.savez_compressed(dir_a / "norm.npz", mean=v51_mean, std=v51_std)

    # Mode B: Pure Scratch
    real_b, mean_b, std_b = load_real_group(exps, classes, mean=None, std=None)
    sim_b = w5sim.load_sim_group(exps, classes, mean=mean_b, std=std_b) if use_sim else {}
    models_b = w5sim.train_5seed_real_sim(
        real_b, sim_b, exps, len(classes), device,
        steps=900 if use_sim else 800, lr=3e-4, sim_ratio=sim_ratio if use_sim else 0.0,
        warm_start_dir=None, tag=f"{group_name}_Scratch",
    )
    dir_b = g_root / "mode_b_scratch"
    dir_b.mkdir(parents=True, exist_ok=True)
    for idx, mdl in enumerate(models_b):
        torch.save(mdl.state_dict(), dir_b / f"member-{idx}.pt")
    np.savez_compressed(dir_b / "norm.npz", mean=mean_b, std=std_b)

    res: dict[str, Any] = {"blind": {}}
    print(f"\n=== {group_name.upper()} — UNSEEN BLIND vs DEPLOYED UNIVERSAL v5.1 ===")
    print(f"{'Experiment':15s} | {'Model':14s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 88)
    for exp_id in exps:
        brecs, fdir = blind_by_exp[exp_id]
        r_old = v51_extra.get(exp_id)
        r_a = v5.eval_v5_records(models_a, exp_id, brecs, fdir, classes, v51_mean, v51_std, device)
        r_b = v5.eval_v5_records(models_b, exp_id, brecs, fdir, classes, mean_b, std_b, device)
        r_a["member_variance"] = v5.eval_v5_member_variance(models_a, exp_id, brecs, fdir, classes, v51_mean, v51_std, device)
        r_b["member_variance"] = v5.eval_v5_member_variance(models_b, exp_id, brecs, fdir, classes, mean_b, std_b, device)
        res["blind"][exp_id] = {"v5_1": r_old, "mode_a_warm_ft": r_a, "mode_b_scratch": r_b}
        if r_old:
            print(f"{exp_id:15s} | {'v5.1 baseline':14s} | {r_old['window_acc']:7.2%} {r_old['macro_f1']:7.2%} {r_old['grounded_step']:7.2%} {r_old['f1@0.25']:7.2%} {r_old['f1@0.50']:7.2%} {r_old['edit']:7.2%}")
        for lbl, row in (("ModeA WarmFT", r_a), ("ModeB Scratch", r_b)):
            mv = row["member_variance"]["macro_f1"]
            print(
                f"{exp_id:15s} | {lbl:14s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} "
                f"{row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%} "
                f"| rej={row['reject_rate']:5.1%} std(mF1)={mv['std']:5.2%}"
            )
    return res


def main() -> None:
    global OUT_ROOT
    ap = argparse.ArgumentParser(description="Train Wave 6 & Wave 7 v5 specialists with optics real-only control.")
    ap.add_argument("--only", choices=("all", "optics", "chem", "bio"), default="all")
    ap.add_argument("--sim-ratio", type=float, default=0.35, help="Sim mix ratio for optics_v5.")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    OUT_ROOT = args.out_root
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)

    with np.load(V51_DIR / "norm.npz", allow_pickle=False) as z:
        v51_mean, v51_std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
    v51_extra = json.loads(V51_REPORT.read_text(encoding="utf-8")).get("extra_blind", {})

    w2_recs = w2.load_wave2_records()
    w3_by = w3.load_wave3_records()
    blind_by_exp = {
        "optics": (w3_by["optics"], w3.FEAT_DIR),
        "redox": ([r for r in w2_recs if r["experiment"] == "redox" and r["split"] == "blind"], w2.FEAT_DIR),
        "organic": ([r for r in w3_by["organic"] if r["split"] == "blind"], w3.FEAT_DIR),
        "precipitation": ([r for r in w2_recs if r["experiment"] == "precipitation" and r["split"] == "blind"], w2.FEAT_DIR),
        "enzyme": ([r for r in w2_recs if r["experiment"] == "enzyme" and r["split"] == "blind"], w2.FEAT_DIR),
        "cell": (w3_by["cell"], w3.FEAT_DIR),
    }

    report: dict[str, Any] = {}
    if args.only in ("all", "optics"):
        report["optics_real_only"] = run_specialist_group(
            "optics_v5_real_only", ("optics",), classes, device, v51_mean, v51_std, v51_extra, blind_by_exp, use_sim=False, sim_ratio=0.0
        )
        report["optics"] = run_specialist_group(
            "optics_v5", ("optics",), classes, device, v51_mean, v51_std, v51_extra, blind_by_exp, use_sim=True, sim_ratio=args.sim_ratio
        )
    if args.only in ("all", "chem"):
        report["chem"] = run_specialist_group(
            "chem_v5", ("redox", "organic", "precipitation"), classes, device, v51_mean, v51_std, v51_extra, blind_by_exp, use_sim=False
        )
    if args.only in ("all", "bio"):
        report["bio"] = run_specialist_group(
            "bio_v5", ("enzyme", "cell"), classes, device, v51_mean, v51_std, v51_extra, blind_by_exp, use_sim=False
        )

    rep_name = "wave6_7_v5_report.json" if args.only == "all" else f"wave6_7_v5_{args.only}_report.json"
    (OUT_ROOT / rep_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report to {OUT_ROOT / rep_name}", flush=True)


if __name__ == "__main__":
    main()
