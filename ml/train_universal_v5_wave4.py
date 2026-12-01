"""Train Universal v5 + Wave 4 wetlab boost (thermodynamics +11, titration +17, dna +20 real unique-uploader videos)
and benchmark side-by-side against deployed Universal v5.1 on confirm_v2, wave2_blind, electricity_blind_v1, and extra_blind.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import prepare_wave4_features as w4
import run_confirm_v2 as confirm_v2
import run_electricity_b3d100_mstcn2 as mstcn
import run_real33_experiment as real33
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import train_universal_v43 as v43
import train_universal_v5 as v5

OUT_ROOT = ROOT / "output/universal-v5-wave4-bal-20261130"
DEPLOYED_V51_META = ROOT / "backend/models/universal-v5/DEPLOYMENT.json"


def compute_experiment_balanced_class_weights(
    by_exp: dict[str, list[dict[str, Any]]], num_classes: int, device: torch.device
) -> torch.Tensor:
    """Match uniform-per-experiment batch sampling: normalize class frequencies within each experiment first."""
    avg_freq = np.zeros(num_classes, dtype=np.float64)
    n_exps = 0
    for items in by_exp.values():
        if not items:
            continue
        exp_counts = np.zeros(num_classes, dtype=np.float64)
        for it in items:
            y = it["y"]
            valid = y[y >= 0]
            if len(valid):
                exp_counts += np.bincount(valid, minlength=num_classes)
        tot = float(exp_counts.sum())
        if tot > 0:
            avg_freq += exp_counts / tot
            n_exps += 1
    if n_exps > 0:
        avg_freq /= float(n_exps)
    weights = np.ones(num_classes, dtype=np.float32)
    present = avg_freq > 0
    weights[present] = (avg_freq[present] ** -0.5).astype(np.float32)
    weights[present] /= float(weights[present].mean())
    weights = np.clip(weights, 0.5, 4.0)
    return torch.from_numpy(weights).to(device)


def load_all_v5_wave4_training_data(classes: list[str], device: torch.device):
    heldout_ids, heldout_uploaders = w4.collect_heldout_ids_and_uploaders()
    w4_records = w4.load_wave4_records()

    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        ann_train, _, pend_train, _ = elec_round.load_frozen_dataset(backbone, device)
        elec_real_train, _ = elec_round.load_new_electricity_dataset(
            real33.ANN_REAL33, real33.FEAT_REAL33, backbone, device
        )
    finally:
        backbone.release()
    sim_elec = elec_round.load_sim_electricity_dataset(mstcn.DEFAULT_SIM_DIR, mstcn.DEFAULT_SIM_FEATURES, device)

    w1_train = w3._make_video_dicts([r for r in w1.load_wave1_records() if r["split"] == "train"], w1.FEAT_DIR, classes, "wave1")
    w2_train = w3._make_video_dicts([r for r in w2.load_wave2_records() if r["split"] == "train"], w2.FEAT_DIR, classes, "wave2")
    w3_by = w3.load_wave3_records()
    w3_train = (
        w3._make_video_dicts(w3_by["hooke_spring"], w3.FEAT_DIR, classes, "wave3")
        + w3._make_video_dicts([r for r in w3_by["organic"] if r["split"] == "train"], w3.FEAT_DIR, classes, "wave3")
        + w3._make_video_dicts([r for r in w3_by["microscope"] if r["split"] == "train"], w3.FEAT_DIR, classes, "wave3")
    )
    w4_train = w3._make_video_dicts(w4_records, w4.FEAT_DIR, classes, "wave4")

    real_groups: list[tuple[list[dict[str, Any]], Path, str | None]] = [
        (ann_train + pend_train, elec_round.FROZEN_DINO_FEATURES, None),
        (elec_real_train, real33.FEAT_REAL33 / "dino", "electricity"),
        (w1_train, w1.FEAT_DIR / "dino", None),
        (w2_train, w2.FEAT_DIR / "dino", None),
        (w3_train, w3.FEAT_DIR / "dino", None),
        (w4_train, w4.FEAT_DIR / "dino", None),
    ]

    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_real: set[str] = set()
    real_feats_for_norm: list[np.ndarray] = []
    vj_present_count = 0

    for group, dino_dir, forced_exp in real_groups:
        for v in group:
            vid = str(v["id"])
            if vid in heldout_ids:
                raise RuntimeError(f"LEAKAGE DETECTED: {vid}")
            if vid in seen_real:
                continue
            seen_real.add(vid)
            exp_id = forced_exp or v4._infer_frozen_experiment(v)
            with np.load(dino_dir / f"{vid}.npz", allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            win_f, has_vj, src_tag = v5.build_v5_window_features(vid, v["rgb"], g, h, p, v["times"])
            vj_present_count += int(has_vj > 0.5)
            y = np.asarray(v["labels"], dtype=np.int64)
            mask = v4._allowed_mask_vec(exp_id, classes)
            y_train = np.where(mask[y] > 0, y, -100).astype(np.int64)
            real_feats_for_norm.append(win_f)
            by_exp[exp_id].append({"id": vid, "experiment": exp_id, "x": win_f, "y": y_train, "mask": mask, "vj_src": src_tag})

    elec_mask = v4._allowed_mask_vec("electricity", classes)
    sim_items: list[dict[str, Any]] = []
    sim_dino_dir = mstcn.DEFAULT_SIM_FEATURES / "dino"
    for v in sim_elec:
        vid = str(v["id"])
        with np.load(sim_dino_dir / f"{vid}.npz", allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        win_f, _, _ = v5.build_v5_window_features(vid, v["rgb"], g, h, p, v["times"])
        y = np.asarray(v["labels"], dtype=np.int64)
        y_train = np.where(elec_mask[y] > 0, y, -100).astype(np.int64)
        sim_items.append({"id": vid, "experiment": "electricity", "x": win_f, "y": y_train, "mask": elec_mask})

    # Experiment-balanced real-only normalization stats (prevents high-count Wave4 experiments from shifting physics stats)
    exp_means, exp_sq_means = [], []
    vj_means, vj_sq_means = [], []
    for items in by_exp.values():
        if not items:
            continue
        arr = np.concatenate([it["x"] for it in items], axis=0)
        exp_means.append(arr.mean(axis=0, dtype=np.float64))
        exp_sq_means.append((arr.astype(np.float64) ** 2).mean(axis=0))
        vjm = arr[:, 13569] > 0.5
        if vjm.any():
            vj_slice = arr[vjm, 11521:13569].astype(np.float64)
            vj_means.append(vj_slice.mean(axis=0))
            vj_sq_means.append((vj_slice ** 2).mean(axis=0))

    mean64 = np.mean(exp_means, axis=0)
    var64 = np.maximum(np.mean(exp_sq_means, axis=0) - mean64 ** 2, 0.0)
    mean = mean64.astype(np.float32)
    std = (np.sqrt(var64) + 1e-6).astype(np.float32)
    mean[11520] = 0.0; std[11520] = 1.0
    mean[13569] = 0.0; std[13569] = 1.0
    if vj_means:
        vjm64 = np.mean(vj_means, axis=0)
        vjv64 = np.maximum(np.mean(vj_sq_means, axis=0) - vjm64 ** 2, 0.0)
        mean[11521:13569] = vjm64.astype(np.float32)
        std[11521:13569] = (np.sqrt(vjv64) + 1e-6).astype(np.float32)

    for items in by_exp.values():
        for it in items:
            it["x"] = ((it["x"] - mean) / std).astype(np.float32)
            no_vj = it["x"][:, 13569] <= 0.5
            if no_vj.any():
                it["x"][no_vj, 11521:13569] = 0.0
    for it in sim_items:
        it["x"] = ((it["x"] - mean) / std).astype(np.float32)
        it["x"][:, 11521:13569] = 0.0

    total_real = sum(len(items) for items in by_exp.values())
    print(f"[V5+Wave4 Data] Loaded {total_real} real videos (V-JEPA2: {vj_present_count}/{total_real}) + {len(sim_items)} sim | dim={mean.shape[0]}", flush=True)
    for k in ("thermodynamics", "titration", "dna", "electricity", "parallelogram", "hooke_spring", "microscope"):
        print(f"  train[{k:15s}] = {len(by_exp.get(k, []))} real videos", flush=True)
    return by_exp, sim_items, mean, std


def train_5seed_v5_steps(by_exp, sim_items, num_classes: int, device: torch.device, steps: int) -> list[v5.UniversalV5Net]:
    exp_ids = sorted(k for k in by_exp if by_exp[k])
    cls_weights = compute_experiment_balanced_class_weights(by_exp, num_classes, device)
    models: list[v5.UniversalV5Net] = []
    for s_idx, seed in enumerate(v5.SEEDS):
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = v5.UniversalV5Net(num_classes, dilations=v5.DILATIONS).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=v5.LR, weight_decay=v5.WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        model.train()
        loss = torch.tensor(0.0, device=device)
        for _ in range(steps):
            xb, yb, mb = v43.sample_batch_full_coverage(rng, exp_ids, by_exp, sim_items)
            xt = torch.from_numpy(xb).to(device)
            yt = torch.from_numpy(yb).to(device)
            mt = torch.from_numpy(mb).to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xt, mt)
            masked_logits = logits.masked_fill(mt.unsqueeze(1) <= 0.5, -1e4)
            ce = F.cross_entropy(masked_logits.reshape(-1, num_classes), yt.reshape(-1), weight=cls_weights, ignore_index=-100)
            logp = F.log_softmax(masked_logits, dim=-1)
            diff = torch.clamp(logp[:, 1:, :] - logp[:, :-1, :], min=-4.0, max=4.0)
            valid_pair = ((yt[:, 1:] != -100) & (yt[:, :-1] != -100)).float().unsqueeze(-1)
            allowed_f = (mt.unsqueeze(1) > 0.5).float()
            tmse = ((diff ** 2) * valid_pair * allowed_f).sum() / (valid_pair * allowed_f).sum().clamp_min(1.0)
            loss = ce + v5.TMSE_WEIGHT * tmse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        models.append(model)
        print(f"[Train V5+Wave4] seed={s_idx} (seed={seed}, steps={steps}) done in {time.perf_counter()-t0:.1f}s (last loss={float(loss.item()):.4f})", flush=True)
    return models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp, sim_items, mean, std = load_all_v5_wave4_training_data(classes, device)
    models = train_5seed_v5_steps(by_exp, sim_items, len(classes), device, steps=args.steps)

    for idx, mdl in enumerate(models):
        torch.save(mdl.state_dict(), OUT_ROOT / f"member-{idx}.pt")
    np.savez_compressed(OUT_ROOT / "norm.npz", mean=mean, std=std)
    (OUT_ROOT / "config.json").write_text(
        json.dumps(
            {
                "actions": classes,
                "arch": "universal_v5_vjepa2",
                "dilations": list(v5.DILATIONS),
                "seeds": list(v5.SEEDS),
                "steps": args.steps,
                "wave4_boost": ["thermodynamics", "titration", "dna"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    v51_meta = json.loads(DEPLOYED_V51_META.read_text(encoding="utf-8"))["benchmarks"]
    v51_c2 = v51_meta["confirm_v2_by_experiment"]
    c2_recs = confirm_v2.load_confirm_records()

    results: dict[str, Any] = {"steps": args.steps, "confirm_v2": {}, "wave2_blind": {}, "electricity_blind": {}, "extra_blind": {}}
    print("\n=== UNIVERSAL v5 + Wave4 Boost vs Deployed Universal v5.1 (confirm_v2) ===")
    print(f"{'Experiment':15s} | {'Model':14s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 88)
    avg_v51, avg_new = [], []
    for exp_id in ("thermodynamics", "titration", "dna", "parallelogram", "hooke_spring", "microscope"):
        r_new = v5.eval_v5_records(models, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean, std, device)
        r_old = v51_c2[exp_id]
        results["confirm_v2"][exp_id] = {"v5_1_baseline": r_old, "v5_wave4": r_new}
        avg_v51.append(r_old); avg_new.append(r_new)
        print(f"{exp_id:15s} | {'v5.1 baseline':14s} | {r_old['window_acc']:7.2%} {r_old['macro_f1']:7.2%} {r_old['grounded_step']:7.2%} {r_old['f1@0.25']:7.2%} {r_old['f1@0.50']:7.2%} {r_old['edit']:7.2%}")
        print(f"{exp_id:15s} | {'v5 + Wave4':14s} | {r_new['window_acc']:7.2%} {r_new['macro_f1']:7.2%} {r_new['grounded_step']:7.2%} {r_new['f1@0.25']:7.2%} {r_new['f1@0.50']:7.2%} {r_new['edit']:7.2%}")

    print("-" * 88)
    for label, arr in (("MACRO v5.1", avg_v51), ("MACRO v5+W4", avg_new)):
        print(
            f"{'6-EXP AVERAGE':15s} | {label:14s} | "
            f"{np.mean([r['window_acc'] for r in arr]):7.2%} "
            f"{np.mean([r['macro_f1'] for r in arr]):7.2%} "
            f"{np.mean([r['grounded_step'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.25'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.50'] for r in arr]):7.2%} "
            f"{np.mean([r['edit'] for r in arr]):7.2%}"
        )

    # Wave2 blind for the 3 boosted wetlab experiments
    w2_recs = w2.load_wave2_records()
    print("\n=== WAVE2 BLIND (3 boosted experiments, 2 unseen videos each) ===")
    for exp_id in ("thermodynamics", "titration", "dna"):
        brecs = [r for r in w2_recs if r["experiment"] == exp_id and r["split"] == "blind"]
        r = v5.eval_v5_records(models, exp_id, brecs, w2.FEAT_DIR, classes, mean, std, device)
        results["wave2_blind"][exp_id] = r
        print(f"{exp_id:15s} | {'v5 + Wave4':14s} | {r['window_acc']:7.2%} {r['macro_f1']:7.2%} {r['grounded_step']:7.2%} {r['f1@0.25']:7.2%} {r['f1@0.50']:7.2%} {r['edit']:7.2%}")

    # Electricity blind v1 + extra unseen sets (zero-regression check)
    elec_b1 = v4._load_elec_blind_recs(real33.ANN_BLIND_V1)
    r_eb1 = v5.eval_v5_records(models, "electricity", elec_b1, real33.FEAT_BLIND_V1, classes, mean, std, device)
    results["electricity_blind"]["blind_v1"] = r_eb1
    print(f"\n{'elec_blind_v1':15s} | {'v5 + Wave4':14s} | {r_eb1['window_acc']:7.2%} {r_eb1['macro_f1']:7.2%} {r_eb1['grounded_step']:7.2%} {r_eb1['f1@0.25']:7.2%} {r_eb1['f1@0.50']:7.2%} {r_eb1['edit']:7.2%} | wire={r_eb1['per_class_f1'].get('wire_connect',0):.2%} adj={r_eb1['per_class_f1'].get('adjust_instrument',0):.2%}")

    w3_by = w3.load_wave3_records()
    extras = [
        ("organic", [r for r in w3_by["organic"] if r["split"] == "blind"], w3.FEAT_DIR),
        ("redox", [r for r in w2_recs if r["experiment"] == "redox" and r["split"] == "blind"], w2.FEAT_DIR),
        ("precipitation", [r for r in w2_recs if r["experiment"] == "precipitation" and r["split"] == "blind"], w2.FEAT_DIR),
        ("enzyme", [r for r in w2_recs if r["experiment"] == "enzyme" and r["split"] == "blind"], w2.FEAT_DIR),
        ("cell", w3_by["cell"], w3.FEAT_DIR),
        ("optics", w3_by["optics"], w3.FEAT_DIR),
    ]
    print("\n=== EXTRA UNSEEN SETS (v5 + Wave4) ===")
    for exp_id, recs, fdir in extras:
        r = v5.eval_v5_records(models, exp_id, recs, fdir, classes, mean, std, device)
        results["extra_blind"][exp_id] = r
        print(f"{exp_id:15s} | {'v5 + Wave4':14s} | {r['window_acc']:7.2%} {r['macro_f1']:7.2%} {r['grounded_step']:7.2%} {r['f1@0.25']:7.2%} {r['f1@0.50']:7.2%} {r['edit']:7.2%}")

    (OUT_ROOT / "universal_v5_wave4_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report to {OUT_ROOT / 'universal_v5_wave4_report.json'}", flush=True)


if __name__ == "__main__":
    main()
