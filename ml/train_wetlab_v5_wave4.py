"""Train 4-branch V-JEPA 2 Wetlab-v5 specialist on the 63 real unique-uploader videos
(thermodynamics=13, titration=23, dna=27) with ZERO interference to physics/optics/microscope.

Compares two modes side-by-side on confirm_v2 and wave2_blind:
  Mode A: Warm-start fine-tune from deployed Universal v5.1 (400 steps, lr=1e-4)
  Mode B: Pure 3-experiment from-scratch 5-seed UniversalV5Net (800 steps, lr=3e-4)
"""

from __future__ import annotations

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
import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import train_universal_v43 as v43
import train_universal_v5 as v5
import train_universal_v5_wave4 as v5w4

OUT_ROOT = ROOT / "output/wetlab-v5-wave4-20261130"
V51_DIR = ROOT / "backend/models/universal-v5"
TARGET_EXPS = ("thermodynamics", "titration", "dna")


def load_wetlab_63_data(classes: list[str], mean: np.ndarray | None = None, std: np.ndarray | None = None):
    heldout_ids, _ = w4.collect_heldout_ids_and_uploaders()
    w2_train = w3._make_video_dicts(
        [r for r in w2.load_wave2_records() if r["split"] == "train" and r["experiment"] in TARGET_EXPS],
        w2.FEAT_DIR,
        classes,
        "wave2",
    )
    w4_train = w3._make_video_dicts(w4.load_wave4_records(TARGET_EXPS), w4.FEAT_DIR, classes, "wave4")

    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    raw_groups = [
        (w2_train, w2.FEAT_DIR / "dino"),
        (w4_train, w4.FEAT_DIR / "dino"),
    ]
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
            win_f, has_vj, src_tag = v5.build_v5_window_features(vid, v["rgb"], g, h, p, v["times"])
            y = np.asarray(v["labels"], dtype=np.int64)
            mask = v4._allowed_mask_vec(exp_id, classes)
            y_train = np.where(mask[y] > 0, y, -100).astype(np.int64)
            by_exp[exp_id].append({"id": vid, "experiment": exp_id, "x": win_f, "y": y_train, "mask": mask, "vj_src": src_tag})

    if mean is None or std is None:
        exp_means, exp_sq = [], []
        vj_means, vj_sq = [], []
        for items in by_exp.values():
            arr = np.concatenate([it["x"] for it in items], axis=0)
            exp_means.append(arr.mean(axis=0, dtype=np.float64))
            exp_sq.append((arr.astype(np.float64) ** 2).mean(axis=0))
            vjm = arr[:, 13569] > 0.5
            if vjm.any():
                s = arr[vjm, 11521:13569].astype(np.float64)
                vj_means.append(s.mean(axis=0))
                vj_sq.append((s ** 2).mean(axis=0))
        m64 = np.mean(exp_means, axis=0)
        v64 = np.maximum(np.mean(exp_sq, axis=0) - m64 ** 2, 0.0)
        mean = m64.astype(np.float32)
        std = (np.sqrt(v64) + 1e-6).astype(np.float32)
        mean[11520] = 0.0; std[11520] = 1.0
        mean[13569] = 0.0; std[13569] = 1.0
        if vj_means:
            vm64 = np.mean(vj_means, axis=0)
            vv64 = np.maximum(np.mean(vj_sq, axis=0) - vm64 ** 2, 0.0)
            mean[11521:13569] = vm64.astype(np.float32)
            std[11521:13569] = (np.sqrt(vv64) + 1e-6).astype(np.float32)

    for items in by_exp.values():
        for it in items:
            it["x"] = ((it["x"] - mean) / std).astype(np.float32)
            no_vj = it["x"][:, 13569] <= 0.5
            if no_vj.any():
                it["x"][no_vj, 11521:13569] = 0.0

    counts = {k: len(by_exp[k]) for k in TARGET_EXPS}
    print(f"[Wetlab-v5 Data] Loaded {sum(counts.values())} real videos | {counts}", flush=True)
    return by_exp, mean, std


def train_5seed_wetlab(
    by_exp: dict[str, list[dict[str, Any]]],
    num_classes: int,
    device: torch.device,
    *,
    steps: int,
    lr: float,
    warm_start_dir: Path | None,
    tag: str,
) -> list[v5.UniversalV5Net]:
    exp_ids = list(TARGET_EXPS)
    cls_weights = v5w4.compute_experiment_balanced_class_weights(by_exp, num_classes, device)
    models: list[v5.UniversalV5Net] = []
    for s_idx, seed in enumerate(v5.SEEDS):
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = v5.UniversalV5Net(num_classes, dilations=v5.DILATIONS).to(device)
        if warm_start_dir is not None:
            sd = torch.load(warm_start_dir / f"member-{s_idx}.pt", map_location=device, weights_only=True)
            model.load_state_dict(sd, strict=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=v5.WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        model.train()
        loss = torch.tensor(0.0, device=device)
        for _ in range(steps):
            xb, yb, mb = v43.sample_batch_full_coverage(rng, exp_ids, by_exp, [])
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
        print(f"[{tag}] seed={s_idx} done in {time.perf_counter()-t0:.1f}s (last loss={float(loss.item()):.4f})", flush=True)
    return models


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)

    # Mode A: Warm-start from Universal v5.1 (uses v5.1 norm.npz)
    with np.load(V51_DIR / "norm.npz", allow_pickle=False) as z:
        v51_mean, v51_std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
    by_exp_a, _, _ = load_wetlab_63_data(classes, mean=v51_mean, std=v51_std)
    models_a = train_5seed_wetlab(by_exp_a, len(classes), device, steps=400, lr=1e-4, warm_start_dir=V51_DIR, tag="ModeA_WarmFT")

    dir_a = OUT_ROOT / "mode_a_warm_ft"
    dir_a.mkdir(parents=True, exist_ok=True)
    for idx, mdl in enumerate(models_a):
        torch.save(mdl.state_dict(), dir_a / f"member-{idx}.pt")
    np.savez_compressed(dir_a / "norm.npz", mean=v51_mean, std=v51_std)

    # Mode B: From-scratch 3-exp specialist (own balanced norm.npz)
    by_exp_b, mean_b, std_b = load_wetlab_63_data(classes, mean=None, std=None)
    models_b = train_5seed_wetlab(by_exp_b, len(classes), device, steps=800, lr=3e-4, warm_start_dir=None, tag="ModeB_Scratch")

    dir_b = OUT_ROOT / "mode_b_scratch"
    dir_b.mkdir(parents=True, exist_ok=True)
    for idx, mdl in enumerate(models_b):
        torch.save(mdl.state_dict(), dir_b / f"member-{idx}.pt")
    np.savez_compressed(dir_b / "norm.npz", mean=mean_b, std=std_b)

    # Evaluate on confirm_v2 AND wave2_blind
    v51_c2 = json.loads((V51_DIR / "DEPLOYMENT.json").read_text(encoding="utf-8"))["benchmarks"]["confirm_v2_by_experiment"]
    c2_recs = confirm_v2.load_confirm_records()
    w2_recs = w2.load_wave2_records()

    report: dict[str, Any] = {"confirm_v2": {}, "wave2_blind": {}}
    print("\n=== CONFIRM_V2 (3 Wetlab Experiments): v5.1 vs ModeA (WarmFT) vs ModeB (Scratch) ===")
    print(f"{'Experiment':15s} | {'Model':14s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 88)
    avgs = {"v5.1": [], "ModeA": [], "ModeB": []}
    for exp_id in TARGET_EXPS:
        r_old = v51_c2[exp_id]
        r_a = v5.eval_v5_records(models_a, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, v51_mean, v51_std, device)
        r_b = v5.eval_v5_records(models_b, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean_b, std_b, device)
        report["confirm_v2"][exp_id] = {"v5_1": r_old, "mode_a_warm_ft": r_a, "mode_b_scratch": r_b}
        avgs["v5.1"].append(r_old); avgs["ModeA"].append(r_a); avgs["ModeB"].append(r_b)
        for lbl, row in (("v5.1 baseline", r_old), ("ModeA WarmFT", r_a), ("ModeB Scratch", r_b)):
            print(f"{exp_id:15s} | {lbl:14s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")
    print("-" * 88)
    for lbl, arr in (("3-EXP v5.1", avgs["v5.1"]), ("3-EXP ModeA", avgs["ModeA"]), ("3-EXP ModeB", avgs["ModeB"])):
        print(
            f"{'3-EXP AVERAGE':15s} | {lbl:14s} | "
            f"{np.mean([r['window_acc'] for r in arr]):7.2%} "
            f"{np.mean([r['macro_f1'] for r in arr]):7.2%} "
            f"{np.mean([r['grounded_step'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.25'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.50'] for r in arr]):7.2%} "
            f"{np.mean([r['edit'] for r in arr]):7.2%}"
        )

    print("\n=== WAVE2_BLIND (2 unseen videos each): ModeA vs ModeB ===")
    for exp_id in TARGET_EXPS:
        brecs = [r for r in w2_recs if r["experiment"] == exp_id and r["split"] == "blind"]
        r_a = v5.eval_v5_records(models_a, exp_id, brecs, w2.FEAT_DIR, classes, v51_mean, v51_std, device)
        r_b = v5.eval_v5_records(models_b, exp_id, brecs, w2.FEAT_DIR, classes, mean_b, std_b, device)
        report["wave2_blind"][exp_id] = {"mode_a_warm_ft": r_a, "mode_b_scratch": r_b}
        for lbl, row in (("ModeA WarmFT", r_a), ("ModeB Scratch", r_b)):
            print(f"{exp_id:15s} | {lbl:14s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")

    (OUT_ROOT / "wetlab_v5_wave4_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report to {OUT_ROOT / 'wetlab_v5_wave4_report.json'}", flush=True)


if __name__ == "__main__":
    main()
