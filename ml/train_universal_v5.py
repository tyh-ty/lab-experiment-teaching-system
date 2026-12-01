"""Unified Universal v5 (ONE 5-seed 4-branch model for ALL 19 experiments):
Adds 0.5 Hz causal V-JEPA 2 (weights/vjepa2-vitl-ssv2) motion features as a 4th branch alongside
RGB (4608) + DINO (4608) + DINO-hand (2305) -> Protocol FiLM + 5-layer Residual Dilated TCN (d=1,2,4,8,16)
+ full-coverage boundary-padded sampling + clean Protocol-Masked CE + TMSE 0.15.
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
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import experiment_evaluation as ev
import predict_universal_video as served
import run_confirm_v2 as confirm_v2
import run_electricity_b3d100_mstcn2 as mstcn
import run_real33_experiment as real33
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import run_wave3_all as w3
import temporal_viterbi_eval as tve
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic
import train_universal_v4 as v4

OUT_ROOT = ROOT / "output/universal-v5.1-20261129"
VJEPA_DIRS = (
    ROOT / "output/vjepa2-v5-20261129/features",
    ROOT / "output/gate2-vjepa2-elec-20261129/features",
    ROOT / "output/vjepa2-20261102/features",
    ROOT / "output/sim-rigid-b3d-20261130/features/vjepa2",
    ROOT / "output/sim-wetlab-b3d-20261130/features/vjepa2",
)
DILATIONS = (1, 2, 4, 8, 16)
CLIP_LEN = 192
SUP_LEN = 64
PAD_SIDE = (CLIP_LEN - SUP_LEN) // 2
BATCH_CLIPS = 8
STEPS = 1200
LR = 3e-4
WD = 1e-2
TMSE_WEIGHT = 0.15
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)


def load_vjepa_aligned(vid: str, times: np.ndarray, n_frames: int) -> tuple[np.ndarray, float, str]:
    """Load causal 0.5 Hz V-JEPA 2 features [W, 2048] aligned to exact target endpoints (0, 10, 20, ..., last_frame)."""
    for d in VJEPA_DIRS:
        p = d / f"{vid}.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            ends = z["ends"].astype(np.int64)
            feats = (z["chrono"] if "chrono" in z.files else z["features"]).astype(np.float32)
        if feats.ndim != 2 or feats.shape[1] != 2048 or len(ends) != len(feats):
            raise ValueError(f"Corrupt V-JEPA2 cache {p}: ends={ends.shape} feats={feats.shape}")
        if not np.all(np.isfinite(feats)):
            raise ValueError(f"Non-finite values in V-JEPA2 cache {p}")
        # Map historical dense caches (step=3) onto exact live 0.5 Hz target endpoints (0, 10, 20, ..., last_frame)
        if len(ends) >= 4 and int(np.median(np.diff(ends))) <= 4:
            last_end = max(int(ends[-1]), max(0, n_frames - 1))
            target_ends = np.arange(0, last_end + 1, 10, dtype=np.int64)
            if len(target_ends) == 0 or target_ends[-1] != last_end:
                target_ends = np.append(target_ends, last_end)
            src_idx = np.clip(np.searchsorted(ends, target_ends, side="right") - 1, 0, len(feats) - 1)
            ends = target_ends
            feats = feats[src_idx]
        clip_times = ends.astype(np.float32) / 5.0
        idx = np.clip(np.searchsorted(clip_times, times, side="right") - 1, 0, len(feats) - 1)
        return feats[idx].astype(np.float32), 1.0, d.parent.name
    return np.zeros((len(times), 2048), dtype=np.float32), 0.0, "missing"


def build_v5_window_features(
    vid: str, rgb: np.ndarray, g: np.ndarray, h: np.ndarray, p: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, float, str]:
    base_f = v4._build_window_features(rgb, g, h, p, times)  # [W, 11521]
    vj_f, has_vj, src_tag = load_vjepa_aligned(vid, times, len(rgb))  # [W, 2048]
    has_col = np.full((len(times), 1), has_vj, dtype=np.float32)
    return np.concatenate((base_f, vj_f, has_col), axis=1), has_vj, src_tag  # [W, 13570]


def load_all_v5_training_data(classes: list[str], device: torch.device):
    heldout_ids: set[str] = set()
    for p in (real33.ANN_BLIND_V1, real33.ANN_BLIND_V2):
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            heldout_ids.update(d.get("videos", {}).keys())
            heldout_ids.update(d.get("holdout", []))
    for recs in confirm_v2.load_confirm_records().values():
        heldout_ids.update(r["bvid"] for r in recs)
    for r in w1.load_wave1_records():
        if r["split"] == "blind":
            heldout_ids.add(r["bvid"])
    for r in w2.load_wave2_records():
        if r["split"] == "blind":
            heldout_ids.add(r["bvid"])
    for recs in w3.load_wave3_records().values():
        for r in recs:
            if r["split"] in ("blind", "eval"):
                heldout_ids.add(r["bvid"])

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

    real_groups: list[tuple[list[dict[str, Any]], Path, str | None]] = [
        (ann_train + pend_train, elec_round.FROZEN_DINO_FEATURES, None),
        (elec_real_train, real33.FEAT_REAL33 / "dino", "electricity"),
        (w1_train, w1.FEAT_DIR / "dino", None),
        (w2_train, w2.FEAT_DIR / "dino", None),
        (w3_train, w3.FEAT_DIR / "dino", None),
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
            win_f, has_vj, src_tag = build_v5_window_features(vid, v["rgb"], g, h, p, v["times"])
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
        win_f, _, _ = build_v5_window_features(vid, v["rgb"], g, h, p, v["times"])
        y = np.asarray(v["labels"], dtype=np.int64)
        y_train = np.where(elec_mask[y] > 0, y, -100).astype(np.int64)
        sim_items.append({"id": vid, "experiment": "electricity", "x": win_f, "y": y_train, "mask": elec_mask})

    # Real-only normalization stats (compute V-JEPA stats ONLY over windows where has_vjepa == 1.0!)
    pooled = np.concatenate(real_feats_for_norm, axis=0)
    mean = pooled.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = (pooled.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    # Keep binary flags unnormalized: hand_seen at 11520, has_vjepa at 13569
    mean[11520] = 0.0; std[11520] = 1.0
    mean[13569] = 0.0; std[13569] = 1.0
    vj_mask = pooled[:, 13569] > 0.5
    if vj_mask.any():
        mean[11521:13569] = pooled[vj_mask, 11521:13569].mean(axis=0, dtype=np.float64).astype(np.float32)
        std[11521:13569] = (pooled[vj_mask, 11521:13569].std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)

    for items in by_exp.values():
        for it in items:
            it["x"] = ((it["x"] - mean) / std).astype(np.float32)
            # Zero out V-JEPA slice where has_vjepa == 0
            no_vj = it["x"][:, 13569] <= 0.5
            if no_vj.any():
                it["x"][no_vj, 11521:13569] = 0.0
    for it in sim_items:
        it["x"] = ((it["x"] - mean) / std).astype(np.float32)
        it["x"][:, 11521:13569] = 0.0

    total_real = sum(len(v) for v in by_exp.values())
    print(f"[V5 Data] Loaded {total_real} real videos (V-JEPA2 covered: {vj_present_count}/{total_real}) + {len(sim_items)} sim | dim={mean.shape[0]}", flush=True)
    return by_exp, sim_items, mean, std


class UniversalV5Net(nn.Module):
    """4-branch unified model: RGB(4608) + DINO(4608) + Hand(2304)*hand_seen + V-JEPA2(2048)*has_vjepa."""

    def __init__(self, num_classes: int, dilations: tuple[int, ...] = DILATIONS) -> None:
        super().__init__()
        self.rgb_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.dino_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.hand_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(2304, 128), nn.LayerNorm(128), nn.GELU())
        self.vjepa_proj = nn.Sequential(nn.Dropout(0.30), nn.Linear(2048, 128), nn.LayerNorm(128), nn.GELU())
        self.trunk = nn.Sequential(
            nn.Linear(128 * 4 + 2, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.film = nn.Sequential(nn.Linear(num_classes, 64), nn.GELU(), nn.Linear(64, 384))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.base_head = nn.Linear(192, num_classes)
        self.tcn = nn.Sequential(*[v4.ResidualDilatedBlock(192, dilation=d, dropout=0.25) for d in dilations])
        self.delta_head = nn.Linear(192, num_classes)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, x: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
        r = x[..., :4608]
        g = x[..., 4608:9216]
        h = x[..., 9216:11520]
        p = x[..., 11520:11521]
        vj = x[..., 11521:13569]
        hv = x[..., 13569:13570]

        er = self.rgb_proj(r)
        eg = self.dino_proj(g)
        eh = self.hand_proj(h) * p
        evj = self.vjepa_proj(vj) * hv
        feat = self.trunk(torch.cat((er, eg, eh, evj, p, hv), dim=-1))

        gamma, beta = self.film(allowed_mask).unsqueeze(1).chunk(2, dim=-1)
        feat_mod = (1.0 + gamma) * feat + beta
        return self.base_head(feat_mod) + self.delta_head(self.tcn(feat_mod))


def train_5seed_v5(by_exp, sim_items, num_classes: int, device: torch.device) -> list[UniversalV5Net]:
    import train_universal_v43 as v43

    exp_ids = sorted(k for k in by_exp if by_exp[k])
    cls_weights = v4._compute_class_weights(by_exp, num_classes, device)
    models: list[UniversalV5Net] = []
    for s_idx, seed in enumerate(SEEDS):
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = UniversalV5Net(num_classes, dilations=DILATIONS).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
        model.train()
        for _ in range(STEPS):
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
            loss = ce + TMSE_WEIGHT * tmse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        models.append(model)
        print(f"[Train V5] seed={s_idx} (seed={seed}) done in {time.perf_counter()-t0:.1f}s (last loss={float(loss.item()):.4f})", flush=True)
    return models


@torch.inference_mode()
def predict_v5_ensemble(models, vid, rgb, g, h, p, times, exp_id, classes, mean, std, device, *, zero_motion: bool = False) -> np.ndarray:
    win_f, has_vj, _ = build_v5_window_features(vid, rgb, g, h, p, times)
    win_f = ((win_f - mean) / std).astype(np.float32)
    if has_vj <= 0.5 or zero_motion:
        win_f[:, 11521:13569] = 0.0
        if zero_motion:
            win_f[:, 13569] = 0.0
    mask = v4._allowed_mask_vec(exp_id, classes)
    xt = torch.from_numpy(win_f[None, ...]).to(device)
    mt = torch.from_numpy(mask[None, ...]).to(device)
    probs_sum = None
    for mdl in models:
        logits = mdl(xt, mt)[0]
        pr = F.softmax(logits.masked_fill(mt[0].unsqueeze(0) <= 0.5, -1e4) / 0.9, dim=-1).cpu().numpy()
        probs_sum = pr if probs_sum is None else probs_sum + pr
    return probs_sum / float(len(models))


def eval_v5_records(models, exp_id, recs, feat_dir, classes, mean, std, device) -> dict[str, Any]:
    proto = ev.build_protocol(exp_id)
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
    tot_corr = tot_win = grd_hits = grd_tot = 0
    all_gt, all_pred = [], []
    all_max_probs: list[float] = []
    f25_tp = f25_fp = f25_fn = f50_tp = f50_fp = f50_fn = 0
    edits = []
    for rec in recs:
        bvid = rec["bvid"]
        rgb = np.load(feat_dir / "rgb" / f"{bvid}.npy").astype(np.float32)
        with np.load(feat_dir / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        times = served.window_times(len(rgb))
        probs = predict_v5_ensemble(models, bvid, rgb, g, h, p, times, exp_id, classes, mean, std, device)
        if len(probs) > 0:
            all_max_probs.extend(probs.max(axis=-1).astype(float).tolist())
        obs = served.recognize(probs, times, classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
        gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
        pr_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]
        gt_lbls = [next((s["label"] for s in gt_segs if s["start"] <= t < s["end"]), "background") for t in times]
        pr_lbls = [next((s["label"] for s in pr_segs if s["start"] <= t < s["end"]), "background") for t in times]
        tot_corr += sum(a == b for a, b in zip(gt_lbls, pr_lbls))
        tot_win += len(times)
        all_gt.extend(gt_lbls); all_pred.extend(pr_lbls)
        f1s = tve.segment_f1_at_tiou(pr_segs, gt_segs, thresholds=(0.25, 0.50))
        f25_tp += f1s[0.25]["tp"]; f25_fp += f1s[0.25]["fp"]; f25_fn += f1s[0.25]["fn"]
        f50_tp += f1s[0.50]["tp"]; f50_fp += f1s[0.50]["fp"]; f50_fn += f1s[0.50]["fn"]
        edits.append(tve.edit_score(pr_segs, gt_segs))
        sm = tve.time_grounded_step_metrics(pr_segs, gt_segs, proto)
        grd_hits += sm["grounded"]["hit"] + sm["grounded"]["reject"]
        grd_tot += len(proto["steps"])
    target_lbls = sorted(set(allowed) | {"background"})
    cls_f1 = {}
    cls_support = {}
    for lbl in target_lbls:
        tp = sum(a == lbl and b == lbl for a, b in zip(all_gt, all_pred))
        fp = sum(a != lbl and b == lbl for a, b in zip(all_gt, all_pred))
        fn = sum(a == lbl and b != lbl for a, b in zip(all_gt, all_pred))
        cls_f1[lbl] = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        cls_support[lbl] = int(sum(a == lbl for a in all_gt))
    f25 = (2 * f25_tp) / (2 * f25_tp + f25_fp + f25_fn) if (2 * f25_tp + f25_fp + f25_fn) else 0.0
    f50 = (2 * f50_tp) / (2 * f50_tp + f50_fp + f50_fn) if (2 * f50_tp + f50_fp + f50_fn) else 0.0
    n_non_bg_gt = sum(a != "background" for a in all_gt)
    n_non_bg_rejected = sum(a != "background" and b == "background" for a, b in zip(all_gt, all_pred))
    return {
        "window_acc": tot_corr / max(tot_win, 1),
        "macro_f1": float(np.mean(list(cls_f1.values()))),
        "grounded_step": grd_hits / max(grd_tot, 1),
        "f1@0.25": f25,
        "f1@0.50": f50,
        "edit": float(np.mean(edits)) if edits else 0.0,
        "mean_max_prob": float(np.mean(all_max_probs)) if all_max_probs else 0.0,
        "low_conf_rate": float(np.mean([p < 0.50 for p in all_max_probs])) if all_max_probs else 0.0,
        "bg_pred_rate": sum(b == "background" for b in all_pred) / max(tot_win, 1),
        "reject_rate": n_non_bg_rejected / max(n_non_bg_gt, 1),
        "per_class_f1": cls_f1,
        "per_class_support": cls_support,
    }


def eval_v5_member_variance(models, exp_id, recs, feat_dir, classes, mean, std, device) -> dict[str, Any]:
    """Evaluate each ensemble member independently to quantify multi-seed dispersion."""
    rows = [eval_v5_records([mdl], exp_id, recs, feat_dir, classes, mean, std, device) for mdl in models]
    def _stats(key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in rows]
        return {
            "mean": float(np.mean(vals)) if vals else 0.0,
            "std": float(np.std(vals)) if vals else 0.0,
            "min": float(np.min(vals)) if vals else 0.0,
            "max": float(np.max(vals)) if vals else 0.0,
        }
    return {
        "n_members": len(rows),
        "window_acc": _stats("window_acc"),
        "macro_f1": _stats("macro_f1"),
        "f1@0.50": _stats("f1@0.50"),
        "reject_rate": _stats("reject_rate"),
    }


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp, sim_items, mean, std = load_all_v5_training_data(classes, device)
    models = train_5seed_v5(by_exp, sim_items, len(classes), device)

    for idx, mdl in enumerate(models):
        torch.save(mdl.state_dict(), OUT_ROOT / f"member-{idx}.pt")
    np.savez_compressed(OUT_ROOT / "norm.npz", mean=mean, std=std)
    (OUT_ROOT / "config.json").write_text(
        json.dumps({"actions": classes, "arch": "universal_v5_vjepa2", "dilations": list(DILATIONS), "seeds": list(SEEDS)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    c2_rep = json.loads((confirm_v2.OUT_ROOT / "confirm_v2_report.json").read_text(encoding="utf-8"))["by_experiment"]
    v43_rep = json.loads((ROOT / "output/universal-v4.3-20261128/universal_v4_3_report.json").read_text(encoding="utf-8"))
    c2_recs = confirm_v2.load_confirm_records()

    results: dict[str, Any] = {"confirm_v2": {}, "electricity_blind": {}, "extra_blind": {}}
    print("\n=== UNIVERSAL v5 (5-seed, 4-branch + 0.5 Hz V-JEPA 2) vs v4.3 vs 4 SPECIALISTS (confirm_v2) ===")
    print(f"{'Experiment':15s} | {'Model':18s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 92)
    avg_spec, avg_v43, avg_v5 = [], [], []
    for exp_id in ("parallelogram", "hooke_spring", "dna", "thermodynamics", "titration", "microscope"):
        r5 = eval_v5_records(models, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean, std, device)
        r43 = v43_rep["confirm_v2"][exp_id]["universal_v4_3"]
        rspec = c2_rep[exp_id]["packaged_specialist"]
        results["confirm_v2"][exp_id] = {"routed_specialist": rspec, "universal_v4_3": r43, "universal_v5": r5}
        avg_spec.append(rspec); avg_v43.append(r43); avg_v5.append(r5)
        for label, row in results["confirm_v2"][exp_id].items():
            print(f"{exp_id:15s} | {label:18s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")

    print("-" * 92)
    for label, arr in (("MACRO-AVG 4-specs", avg_spec), ("MACRO-AVG ONE v4.3", avg_v43), ("MACRO-AVG ONE v5", avg_v5)):
        print(
            f"{'6-EXP AVERAGE':15s} | {label:18s} | "
            f"{np.mean([r['window_acc'] for r in arr]):7.2%} "
            f"{np.mean([r['macro_f1'] for r in arr]):7.2%} "
            f"{np.mean([r['grounded_step'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.25'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.50'] for r in arr]):7.2%} "
            f"{np.mean([r['edit'] for r in arr]):7.2%}"
        )

    elec_b1 = v4._load_elec_blind_recs(real33.ANN_BLIND_V1)
    r_eb1 = eval_v5_records(models, "electricity", elec_b1, real33.FEAT_BLIND_V1, classes, mean, std, device)
    results["electricity_blind"]["blind_v1"] = r_eb1
    print(f"\n{'elec_blind_v1':15s} | {'universal_v5':18s} | {r_eb1['window_acc']:7.2%} {r_eb1['macro_f1']:7.2%} {r_eb1['grounded_step']:7.2%} {r_eb1['f1@0.25']:7.2%} {r_eb1['f1@0.50']:7.2%} {r_eb1['edit']:7.2%} | wire={r_eb1['per_class_f1'].get('wire_connect',0):.2%} adj={r_eb1['per_class_f1'].get('adjust_instrument',0):.2%}")

    w2_recs = w2.load_wave2_records()
    w3_by = w3.load_wave3_records()
    extras = [
        ("organic", [r for r in w3_by["organic"] if r["split"] == "blind"], w3.FEAT_DIR),
        ("redox", [r for r in w2_recs if r["experiment"] == "redox" and r["split"] == "blind"], w2.FEAT_DIR),
        ("precipitation", [r for r in w2_recs if r["experiment"] == "precipitation" and r["split"] == "blind"], w2.FEAT_DIR),
        ("enzyme", [r for r in w2_recs if r["experiment"] == "enzyme" and r["split"] == "blind"], w2.FEAT_DIR),
        ("cell", w3_by["cell"], w3.FEAT_DIR),
        ("optics", w3_by["optics"], w3.FEAT_DIR),
    ]
    print("\n=== EXTRA UNSEEN SETS (Universal v5) ===")
    for exp_id, recs, fdir in extras:
        r = eval_v5_records(models, exp_id, recs, fdir, classes, mean, std, device)
        results["extra_blind"][exp_id] = r
        print(f"{exp_id:15s} | {'universal_v5':18s} | {r['window_acc']:7.2%} {r['macro_f1']:7.2%} {r['grounded_step']:7.2%} {r['f1@0.25']:7.2%} {r['f1@0.50']:7.2%} {r['edit']:7.2%}")

    (OUT_ROOT / "universal_v5_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
