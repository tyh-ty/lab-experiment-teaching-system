"""Real + Blender 3D Sim joint training for Wave 5 rigid-body v5 specialists:
  1. physics_force_v5_sim: parallelogram (12 real + 30 sim) + hooke_spring (13 real + 30 sim)
  2. microscope_v5_sim:    microscope (19 real + 30 sim)

Compares side-by-side against deployed Wave 5 Real-Only specialists on confirm_v2 and wave1/wave3 blind sets.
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

import predict_universal_video as served
import prepare_rigid_sim_features as sim_prep
import run_confirm_v2 as confirm_v2
import run_wave1_physics_force as w1
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import train_universal_v43 as v43
import train_universal_v5 as v5
import train_universal_v5_wave4 as v5w4
import train_wave5_v5 as w5t

OUT_ROOT = ROOT / "output/wave5-sim600-joint-20261130"
V51_DIR = ROOT / "backend/models/universal-v5"
WAVE5_REAL_REPORT = ROOT / "output/wave5-v5-specialists-20261130/wave5_v5_report.json"


def load_sim_group(
    exps: tuple[str, ...],
    classes: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    use_sim_vjepa2: bool = False,
    sim_root: Path | None = None,
    feat_root: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    s_root = sim_root or sim_prep.SIM_ROOT
    f_root = feat_root or sim_prep.FEAT_ROOT
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    sim_by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    vj_hits = 0
    for exp_id in exps:
        exp_dir = s_root / exp_id
        if not exp_dir.is_dir():
            continue
        mask = v4._allowed_mask_vec(exp_id, classes)
        for vid_dir in sorted(exp_dir.iterdir()):
            info_p = vid_dir / "info.json"
            if not info_p.is_file():
                continue
            vid = vid_dir.name
            rgb_p = f_root / "rgb" / f"{vid}.npy"
            dino_p = f_root / "dino" / f"{vid}.npz"
            if not (rgb_p.is_file() and dino_p.is_file()):
                continue
            info = json.loads(info_p.read_text(encoding="utf-8"))
            rgb = np.load(rgb_p).astype(np.float32)
            with np.load(dino_p, allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            times = served.window_times(len(rgb))
            if len(times) == 0:
                continue
            y = np.full(len(times), cls_to_idx["background"], dtype=np.int64)
            for lbl, s, e in info.get("segments", []):
                if lbl in cls_to_idx:
                    m_seg = (times >= float(s)) & (times < float(e))
                    y[m_seg] = cls_to_idx[lbl]
            win_f, has_vj, _ = v5.build_v5_window_features(vid, rgb, g, h, p, times)
            win_f = ((win_f - mean) / std).astype(np.float32)
            if use_sim_vjepa2 and has_vj > 0.5:
                vj_hits += 1
            else:
                # Sim videos without V-JEPA2 motion prior: keep V-JEPA2 slice & flag strictly 0
                win_f[:, 11521:13570] = 0.0
            y_train = np.where(mask[y] > 0, y, -100).astype(np.int64)
            sim_by_exp[exp_id].append({"id": vid, "experiment": exp_id, "x": win_f, "y": y_train, "mask": mask})
    counts = {e: len(sim_by_exp[e]) for e in exps}
    print(
        f"[Sim Data {exps}] Loaded {sum(counts.values())} simulated videos | {counts} "
        f"| vjepa2={'ON' if use_sim_vjepa2 else 'OFF'} (hits={vj_hits})",
        flush=True,
    )
    return sim_by_exp


def _build_rare_class_anchors(
    real_by_exp: dict[str, list[dict[str, Any]]],
    sim_by_exp: dict[str, list[dict[str, Any]]],
    bg_idx: int,
    rare_frac_thresh: float = 0.05,
) -> dict[str, list[tuple[str, int, int]]]:
    """Identify rare non-background classes (<5% real frames) and index (pool, item_idx, frame_idx) anchors."""
    anchors: dict[str, list[tuple[str, int, int]]] = {}
    for exp_id, real_items in real_by_exp.items():
        counts: dict[int, int] = defaultdict(int)
        total_valid = 0
        for it in real_items:
            y = it["y"]
            valid = y[(y >= 0) & (y != bg_idx)]
            total_valid += int(len(valid))
            for cls_id in np.unique(valid):
                counts[int(cls_id)] += int((valid == cls_id).sum())
        if total_valid == 0:
            continue
        rare_classes = {c for c, n in counts.items() if (n / total_valid) < rare_frac_thresh}
        if not rare_classes:
            continue
        exp_anchors: list[tuple[str, int, int]] = []
        for pool_name, items in (("real", real_items), ("sim", sim_by_exp.get(exp_id) or [])):
            for i_idx, it in enumerate(items):
                y = it["y"]
                for rc in rare_classes:
                    pos = np.flatnonzero(y == rc)
                    if len(pos) > 0:
                        for f_idx in pos[::max(1, len(pos) // 8)]:
                            exp_anchors.append((pool_name, i_idx, int(f_idx)))
        if exp_anchors:
            anchors[exp_id] = exp_anchors
    return anchors


def sample_batch_real_sim(
    rng: np.random.Generator,
    exp_ids: list[str],
    real_by_exp: dict[str, list[dict[str, Any]]],
    sim_by_exp: dict[str, list[dict[str, Any]]],
    sim_ratio: float | dict[str, float] = 0.30,
    rare_anchors: dict[str, list[tuple[str, int, int]]] | None = None,
    rare_class_boost: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, masks = [], [], []
    for _ in range(v43.BATCH_CLIPS):
        exp_id = exp_ids[int(rng.integers(0, len(exp_ids)))]
        exp_ratio = float(sim_ratio.get(exp_id, 0.30)) if isinstance(sim_ratio, dict) else float(sim_ratio)
        sim_pool = sim_by_exp.get(exp_id) or []
        exp_anchors = (rare_anchors or {}).get(exp_id) or []
        anchored_frame: int | None = None
        if rare_class_boost > 0.0 and exp_anchors and rng.random() < rare_class_boost:
            pool_name, i_idx, f_idx = exp_anchors[int(rng.integers(0, len(exp_anchors)))]
            if pool_name == "sim" and exp_ratio <= 0.0:
                real_only = [a for a in exp_anchors if a[0] == "real"]
                if real_only:
                    pool_name, i_idx, f_idx = real_only[int(rng.integers(0, len(real_only)))]
            if pool_name == "sim" and sim_pool and exp_ratio > 0.0:
                item = sim_pool[i_idx]
                anchored_frame = f_idx
            else:
                item = real_by_exp[exp_id][i_idx if pool_name == "real" else int(rng.integers(0, len(real_by_exp[exp_id])))]
                if pool_name == "real":
                    anchored_frame = f_idx
        elif sim_pool and exp_ratio > 0.0 and rng.random() < exp_ratio:
            item = sim_pool[int(rng.integers(0, len(sim_pool)))]
        else:
            pool = real_by_exp[exp_id]
            item = pool[int(rng.integers(0, len(pool)))]
        x, y, m = item["x"], item["y"], item["mask"]
        n = len(x)
        if anchored_frame is not None and n > v43.SUP_LEN:
            lo = max(0, anchored_frame - v43.SUP_LEN + 4)
            hi = min(n - v43.SUP_LEN, max(0, anchored_frame - 4))
            sup_start = int(rng.integers(lo, max(lo + 1, hi + 1)))
        else:
            sup_start = int(rng.integers(0, max(1, n - v43.SUP_LEN + 1))) if n > v43.SUP_LEN else 0
        ctx_start = sup_start - v43.PAD_SIDE
        ctx_end = ctx_start + v43.CLIP_LEN

        xc = np.zeros((v43.CLIP_LEN, x.shape[1]), dtype=np.float32)
        yc = np.full(v43.CLIP_LEN, -100, dtype=np.int64)
        src_s = max(0, ctx_start)
        src_e = min(n, ctx_end)
        dst_s = src_s - ctx_start
        dst_e = dst_s + (src_e - src_s)
        xc[dst_s:dst_e] = x[src_s:src_e]

        sup_src_s = sup_start
        sup_src_e = min(n, sup_start + v43.SUP_LEN)
        yc[v43.PAD_SIDE : v43.PAD_SIDE + (sup_src_e - sup_src_s)] = y[sup_src_s:sup_src_e]
        xs.append(xc); ys.append(yc); masks.append(m)
    return np.stack(xs), np.stack(ys), np.stack(masks)


def train_5seed_real_sim(
    real_by_exp: dict[str, list[dict[str, Any]]],
    sim_by_exp: dict[str, list[dict[str, Any]]],
    exps: tuple[str, ...],
    num_classes: int,
    device: torch.device,
    *,
    steps: int,
    lr: float,
    sim_ratio: float | dict[str, float],
    warm_start_dir: Path | None,
    tag: str,
    rare_class_boost: float = 0.25,
    bg_idx: int = 0,
) -> list[v5.UniversalV5Net]:
    exp_ids = list(exps)
    cls_weights = v5w4.compute_experiment_balanced_class_weights(real_by_exp, num_classes, device)
    rare_anchors = _build_rare_class_anchors(real_by_exp, sim_by_exp, bg_idx=bg_idx) if rare_class_boost > 0.0 else {}
    if rare_anchors:
        print(f"[{tag}] Rare-class anchor sampling active (boost={rare_class_boost:.2f}): { {k: len(v) for k, v in rare_anchors.items()} }", flush=True)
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
            xb, yb, mb = sample_batch_real_sim(
                rng, exp_ids, real_by_exp, sim_by_exp,
                sim_ratio=sim_ratio, rare_anchors=rare_anchors, rare_class_boost=rare_class_boost,
            )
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
    real_only_rep: dict[str, Any],
    c2_recs: dict[str, list[dict[str, Any]]],
    extra_blind_by_exp: dict[str, tuple[list[dict[str, Any]], Path]],
    *,
    sim_ratio: float | dict[str, float] = 0.30,
    rare_class_boost: float = 0.25,
    use_sim_vjepa2: bool = False,
    skip_scratch: bool = False,
) -> dict[str, Any]:
    g_root = OUT_ROOT / group_name
    g_root.mkdir(parents=True, exist_ok=True)
    bg_idx = classes.index("background")

    # Warm-start from Universal v5.1 with configurable per-experiment Blender 3D sim mix
    real_a, _, _ = w5t.load_group_data(exps, classes, mean=v51_mean, std=v51_std)
    sim_a = load_sim_group(exps, classes, mean=v51_mean, std=v51_std, use_sim_vjepa2=use_sim_vjepa2)
    models_a = train_5seed_real_sim(
        real_a, sim_a, exps, len(classes), device,
        steps=500, lr=1e-4, sim_ratio=sim_ratio, warm_start_dir=V51_DIR,
        tag=f"{group_name}_WarmFT_Sim", rare_class_boost=rare_class_boost, bg_idx=bg_idx,
    )
    dir_a = g_root / "mode_a_warm_ft_sim"
    dir_a.mkdir(parents=True, exist_ok=True)
    for idx, mdl in enumerate(models_a):
        torch.save(mdl.state_dict(), dir_a / f"member-{idx}.pt")
    np.savez_compressed(dir_a / "norm.npz", mean=v51_mean, std=v51_std)

    models_b = None
    mean_b = std_b = None
    if not skip_scratch:
        # Pure Scratch with configurable per-experiment Blender 3D sim mix
        real_b, mean_b, std_b = w5t.load_group_data(exps, classes, mean=None, std=None)
        sim_b = load_sim_group(exps, classes, mean=mean_b, std=std_b, use_sim_vjepa2=use_sim_vjepa2)
        models_b = train_5seed_real_sim(
            real_b, sim_b, exps, len(classes), device,
            steps=900, lr=3e-4, sim_ratio=sim_ratio, warm_start_dir=None,
            tag=f"{group_name}_Scratch_Sim", rare_class_boost=rare_class_boost, bg_idx=bg_idx,
        )
        dir_b = g_root / "mode_b_scratch_sim"
        dir_b.mkdir(parents=True, exist_ok=True)
        for idx, mdl in enumerate(models_b):
            torch.save(mdl.state_dict(), dir_b / f"member-{idx}.pt")
        np.savez_compressed(dir_b / "norm.npz", mean=mean_b, std=std_b)

    res: dict[str, Any] = {
        "config": {
            "sim_ratio": sim_ratio,
            "rare_class_boost": rare_class_boost,
            "use_sim_vjepa2": use_sim_vjepa2,
        },
        "confirm_v2": {},
        "extra_blind": {},
        "gate": {},
    }
    print(f"\n=== {group_name.upper()} — CONFIRM_V2 (Real-Only Wave5 vs Real+Sim) ===")
    print(f"{'Experiment':15s} | {'Model':18s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 108)
    for exp_id in exps:
        r_prev = real_only_rep["confirm_v2"][exp_id]["mode_a_warm_ft"]
        r_a = v5.eval_v5_records(models_a, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, v51_mean, v51_std, device)
        r_a["member_variance"] = v5.eval_v5_member_variance(models_a, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, v51_mean, v51_std, device)
        entry: dict[str, Any] = {"wave5_real_only": r_prev, "warm_ft_sim": r_a}
        rows_to_print = [("Wave5 Real-Only", r_prev), ("WarmFT + Sim", r_a)]
        if models_b is not None and mean_b is not None and std_b is not None:
            r_b = v5.eval_v5_records(models_b, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean_b, std_b, device)
            r_b["member_variance"] = v5.eval_v5_member_variance(models_b, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean_b, std_b, device)
            entry["scratch_sim"] = r_b
            rows_to_print.append(("Scratch + Sim", r_b))
        res["confirm_v2"][exp_id] = entry
        for lbl, row in rows_to_print:
            extra = ""
            if "member_variance" in row:
                extra = f" | rej={row['reject_rate']:5.1%} std(mF1)={row['member_variance']['macro_f1']['std']:5.2%}"
            print(f"{exp_id:15s} | {lbl:18s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}{extra}")

    print(f"\n=== {group_name.upper()} — EXTRA BLIND (wave1/wave3 blind) ===")
    for exp_id in exps:
        if exp_id not in extra_blind_by_exp:
            continue
        brecs, fdir = extra_blind_by_exp[exp_id]
        r_prev = real_only_rep["extra_blind"][exp_id]["mode_a_warm_ft"]
        r_a = v5.eval_v5_records(models_a, exp_id, brecs, fdir, classes, v51_mean, v51_std, device)
        r_a["member_variance"] = v5.eval_v5_member_variance(models_a, exp_id, brecs, fdir, classes, v51_mean, v51_std, device)
        entry = {"wave5_real_only": r_prev, "warm_ft_sim": r_a}
        rows_to_print = [("Wave5 Real-Only", r_prev), ("WarmFT + Sim", r_a)]
        if models_b is not None and mean_b is not None and std_b is not None:
            r_b = v5.eval_v5_records(models_b, exp_id, brecs, fdir, classes, mean_b, std_b, device)
            r_b["member_variance"] = v5.eval_v5_member_variance(models_b, exp_id, brecs, fdir, classes, mean_b, std_b, device)
            entry["scratch_sim"] = r_b
            rows_to_print.append(("Scratch + Sim", r_b))
        res["extra_blind"][exp_id] = entry
        for lbl, row in rows_to_print:
            extra = ""
            if "member_variance" in row:
                extra = f" | rej={row['reject_rate']:5.1%} std(mF1)={row['member_variance']['macro_f1']['std']:5.2%}"
            print(f"{exp_id:15s} | {lbl:18s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}{extra}")

        c2_delta = res["confirm_v2"][exp_id]["warm_ft_sim"]["macro_f1"] - res["confirm_v2"][exp_id]["wave5_real_only"]["macro_f1"]
        eb_delta = r_a["macro_f1"] - r_prev["macro_f1"]
        res["gate"][exp_id] = {
            "confirm_v2_delta_macro_f1": round(c2_delta, 4),
            "extra_blind_delta_macro_f1": round(eb_delta, 4),
            "mean_delta_macro_f1": round(0.5 * (c2_delta + eb_delta), 4),
            "promote_recommended": bool(0.5 * (c2_delta + eb_delta) > 0.0 and c2_delta >= -0.01),
        }
    return res


def _parse_ratio_map(raw: str, default_ratio: float) -> float | dict[str, float]:
    if not raw.strip():
        return default_ratio
    out: dict[str, float] = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def main() -> None:
    global OUT_ROOT
    ap = argparse.ArgumentParser(description="Wave 5 Real+Sim joint training with per-exp ratio, rare-class boost & V-JEPA2 toggle.")
    ap.add_argument("--only", choices=("all", "physics_force", "microscope"), default="all")
    ap.add_argument("--sim-ratio", type=float, default=0.30, help="Default sim mix ratio.")
    ap.add_argument("--sim-ratio-map", type=str, default="", help="Per-exp ratios, e.g. parallelogram=0.2,hooke_spring=0.1,microscope=0.1")
    ap.add_argument("--rare-boost", type=float, default=0.25, help="Rare-class anchor sampling probability (0 to disable).")
    ap.add_argument("--use-sim-vjepa2", action="store_true", help="Use extracted V-JEPA2 features for sim videos instead of zeroing.")
    ap.add_argument("--skip-scratch", action="store_true", help="Skip scratch mode for faster WarmFT ablations.")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    OUT_ROOT = args.out_root
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    sim_ratio = _parse_ratio_map(args.sim_ratio_map, args.sim_ratio)

    with np.load(V51_DIR / "norm.npz", allow_pickle=False) as z:
        v51_mean, v51_std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
    real_rep = json.loads(WAVE5_REAL_REPORT.read_text(encoding="utf-8"))
    c2_recs = confirm_v2.load_confirm_records()
    w1_recs = w1.load_wave1_records()
    w3_by = w3.load_wave3_records()
    extra_blind = {
        "parallelogram": ([r for r in w1_recs if r["experiment"] == "parallelogram" and r["split"] == "blind"], w1.FEAT_DIR),
        "hooke_spring": ([r for r in w1_recs if r["experiment"] == "hooke_spring" and r["split"] == "blind"], w1.FEAT_DIR),
        "microscope": ([r for r in w3_by["microscope"] if r["split"] == "blind"], w3.FEAT_DIR),
    }

    report: dict[str, Any] = {}
    if args.only in ("all", "physics_force"):
        report["physics_force"] = run_group(
            "physics_force_v5_sim", ("parallelogram", "hooke_spring"), classes, device, v51_mean, v51_std,
            real_rep["physics_force"], c2_recs, extra_blind,
            sim_ratio=sim_ratio, rare_class_boost=args.rare_boost,
            use_sim_vjepa2=args.use_sim_vjepa2, skip_scratch=args.skip_scratch,
        )
    if args.only in ("all", "microscope"):
        report["microscope"] = run_group(
            "microscope_v5_sim", ("microscope",), classes, device, v51_mean, v51_std,
            real_rep["microscope"], c2_recs, extra_blind,
            sim_ratio=sim_ratio, rare_class_boost=args.rare_boost,
            use_sim_vjepa2=args.use_sim_vjepa2, skip_scratch=args.skip_scratch,
        )

    rep_name = "wave5_sim_joint_report.json" if args.only == "all" else f"wave5_sim_joint_{args.only}_report.json"
    (OUT_ROOT / rep_name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report to {OUT_ROOT / rep_name}", flush=True)


if __name__ == "__main__":
    main()
