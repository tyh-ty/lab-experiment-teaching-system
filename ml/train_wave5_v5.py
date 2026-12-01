"""Train Wave 5 4-branch V-JEPA 2 specialists with ZERO cross-domain interference:
  1. physics-force-v5-wave5: parallelogram + hooke_spring (Mode A WarmFT vs Mode B Scratch)
  2. microscope-v5-wave5: microscope (Mode A WarmFT vs Mode B Scratch)
Evaluates on confirm_v2 and wave1/wave3 blind sets against deployed Universal v5.1.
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
import prepare_wave5_features as w5
import run_confirm_v2 as confirm_v2
import run_wave1_physics_force as w1
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import train_universal_v43 as v43
import train_universal_v5 as v5
import train_universal_v5_wave4 as v5w4

OUT_ROOT = ROOT / "output/wave5-v5-specialists-20261130"
V51_DIR = ROOT / "backend/models/universal-v5"


def _compute_balanced_norm(by_exp: dict[str, list[dict[str, Any]]]) -> tuple[np.ndarray, np.ndarray]:
    exp_means, exp_sq = [], []
    vj_means, vj_sq = [], []
    for items in by_exp.values():
        if not items:
            continue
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
    return mean, std


def load_group_data(
    exps: tuple[str, ...],
    classes: list[str],
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
):
    heldout_ids, _ = w4.collect_heldout_ids_and_uploaders()
    raw_groups: list[tuple[list[dict[str, Any]], Path]] = []

    if "parallelogram" in exps or "hooke_spring" in exps:
        w1_train = w3._make_video_dicts(
            [r for r in w1.load_wave1_records() if r["split"] == "train" and r["experiment"] in exps],
            w1.FEAT_DIR,
            classes,
            "wave1",
        )
        raw_groups.append((w1_train, w1.FEAT_DIR / "dino"))

    w3_by = w3.load_wave3_records()
    if "hooke_spring" in exps:
        raw_groups.append((w3._make_video_dicts(w3_by["hooke_spring"], w3.FEAT_DIR, classes, "wave3"), w3.FEAT_DIR / "dino"))
    if "microscope" in exps:
        mic_train = [r for r in w3_by["microscope"] if r["split"] == "train"]
        raw_groups.append((w3._make_video_dicts(mic_train, w3.FEAT_DIR, classes, "wave3"), w3.FEAT_DIR / "dino"))

    w5_train = w3._make_video_dicts(w5.load_wave5_records(exps), w5.FEAT_DIR, classes, "wave5")
    raw_groups.append((w5_train, w5.FEAT_DIR / "dino"))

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
        mean, std = _compute_balanced_norm(by_exp)

    for items in by_exp.values():
        for it in items:
            it["x"] = ((it["x"] - mean) / std).astype(np.float32)
            no_vj = it["x"][:, 13569] <= 0.5
            if no_vj.any():
                it["x"][no_vj, 11521:13569] = 0.0

    counts = {k: len(by_exp[k]) for k in exps}
    print(f"[Wave5 Data {exps}] Loaded {sum(counts.values())} real videos | {counts}", flush=True)
    return by_exp, mean, std


def train_5seed_group(
    by_exp: dict[str, list[dict[str, Any]]],
    exps: tuple[str, ...],
    num_classes: int,
    device: torch.device,
    *,
    steps: int,
    lr: float,
    warm_start_dir: Path | None,
    tag: str,
) -> list[v5.UniversalV5Net]:
    exp_ids = list(exps)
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


def run_group(
    group_name: str,
    exps: tuple[str, ...],
    classes: list[str],
    device: torch.device,
    v51_mean: np.ndarray,
    v51_std: np.ndarray,
    v51_c2: dict[str, Any],
    c2_recs: dict[str, list[dict[str, Any]]],
    extra_blind_by_exp: dict[str, tuple[list[dict[str, Any]], Path]],
) -> dict[str, Any]:
    g_root = OUT_ROOT / group_name
    g_root.mkdir(parents=True, exist_ok=True)

    # Mode A: Warm-start FT from Universal v5.1
    by_a, _, _ = load_group_data(exps, classes, mean=v51_mean, std=v51_std)
    models_a = train_5seed_group(by_a, exps, len(classes), device, steps=400, lr=1e-4, warm_start_dir=V51_DIR, tag=f"{group_name}_WarmFT")
    dir_a = g_root / "mode_a_warm_ft"
    dir_a.mkdir(parents=True, exist_ok=True)
    for idx, mdl in enumerate(models_a):
        torch.save(mdl.state_dict(), dir_a / f"member-{idx}.pt")
    np.savez_compressed(dir_a / "norm.npz", mean=v51_mean, std=v51_std)

    # Mode B: Pure scratch
    by_b, mean_b, std_b = load_group_data(exps, classes, mean=None, std=None)
    models_b = train_5seed_group(by_b, exps, len(classes), device, steps=800, lr=3e-4, warm_start_dir=None, tag=f"{group_name}_Scratch")
    dir_b = g_root / "mode_b_scratch"
    dir_b.mkdir(parents=True, exist_ok=True)
    for idx, mdl in enumerate(models_b):
        torch.save(mdl.state_dict(), dir_b / f"member-{idx}.pt")
    np.savez_compressed(dir_b / "norm.npz", mean=mean_b, std=std_b)

    res: dict[str, Any] = {"confirm_v2": {}, "extra_blind": {}}
    print(f"\n=== {group_name.upper()} — CONFIRM_V2 ===")
    print(f"{'Experiment':15s} | {'Model':14s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 88)
    for exp_id in exps:
        r_old = v51_c2[exp_id]
        r_a = v5.eval_v5_records(models_a, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, v51_mean, v51_std, device)
        r_b = v5.eval_v5_records(models_b, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean_b, std_b, device)
        res["confirm_v2"][exp_id] = {"v5_1": r_old, "mode_a_warm_ft": r_a, "mode_b_scratch": r_b}
        for lbl, row in (("v5.1 baseline", r_old), ("ModeA WarmFT", r_a), ("ModeB Scratch", r_b)):
            print(f"{exp_id:15s} | {lbl:14s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")

    print(f"\n=== {group_name.upper()} — EXTRA BLIND (wave1/wave3 blind) ===")
    for exp_id in exps:
        if exp_id not in extra_blind_by_exp:
            continue
        brecs, fdir = extra_blind_by_exp[exp_id]
        r_a = v5.eval_v5_records(models_a, exp_id, brecs, fdir, classes, v51_mean, v51_std, device)
        r_b = v5.eval_v5_records(models_b, exp_id, brecs, fdir, classes, mean_b, std_b, device)
        res["extra_blind"][exp_id] = {"mode_a_warm_ft": r_a, "mode_b_scratch": r_b}
        for lbl, row in (("ModeA WarmFT", r_a), ("ModeB Scratch", r_b)):
            print(f"{exp_id:15s} | {lbl:14s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")

    return res


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)

    with np.load(V51_DIR / "norm.npz", allow_pickle=False) as z:
        v51_mean, v51_std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
    v51_c2 = json.loads((V51_DIR / "DEPLOYMENT.json").read_text(encoding="utf-8"))["benchmarks"]["confirm_v2_by_experiment"]
    c2_recs = confirm_v2.load_confirm_records()

    w1_recs = w1.load_wave1_records()
    w3_by = w3.load_wave3_records()
    extra_blind = {
        "parallelogram": ([r for r in w1_recs if r["experiment"] == "parallelogram" and r["split"] == "blind"], w1.FEAT_DIR),
        "hooke_spring": ([r for r in w1_recs if r["experiment"] == "hooke_spring" and r["split"] == "blind"], w1.FEAT_DIR),
        "microscope": ([r for r in w3_by["microscope"] if r["split"] == "blind"], w3.FEAT_DIR),
    }

    report: dict[str, Any] = {}
    report["physics_force"] = run_group(
        "physics_force_v5", ("parallelogram", "hooke_spring"), classes, device, v51_mean, v51_std, v51_c2, c2_recs, extra_blind
    )
    report["microscope"] = run_group(
        "microscope_v5", ("microscope",), classes, device, v51_mean, v51_std, v51_c2, c2_recs, extra_blind
    )

    (OUT_ROOT / "wave5_v5_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report to {OUT_ROOT / 'wave5_v5_report.json'}", flush=True)


if __name__ == "__main__":
    main()
