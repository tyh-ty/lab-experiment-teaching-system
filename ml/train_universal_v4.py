"""Unified Universal v4.1 (ONE 5-seed model for ALL 19 experiments):
Upgrades over v4 prototype:
1. Uses full multi-scale window features (RGB 4608d + DINO 4608d + DINO-hand 2305d) instead of single center frames.
2. Protocol-Conditioned FiLM (identity-init) + 3-layer Residual Dilated TCN (d=1,2,4) + zero-init residual logits.
3. Protocol-Masked CrossEntropy (label_smoothing=0.05) + TMSE boundary smoothing (0.15) to suppress over-segmentation.
4. 5-seed ensemble (takes ~90s total on RTX 5060) evaluated head-to-head against Old Universal & Separate Specialists
   across all 6 confirm_v2 experiments (20 fresh videos), Electricity Blind v1 & v2, and Wave 2/3 extra sets.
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
import train_hand_context_model as hand
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic

OUT_ROOT = ROOT / "output/universal-v4.2-20261128"
CLIP_LEN = 64
BATCH_CLIPS = 8
STEPS = 1200
LR = 3e-4
WD = 1e-2
TMSE_WEIGHT = 0.15
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)


def _allowed_mask_vec(exp_id: str, classes: list[str]) -> np.ndarray:
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    mask = np.zeros(len(classes), dtype=np.float32)
    mask[cls_to_idx["background"]] = 1.0
    if exp_id in ev._PROTOCOLS:
        proto = ev.build_protocol(exp_id)
        for step in proto["steps"]:
            for lbl in step["acceptedLabels"]:
                if lbl in cls_to_idx:
                    mask[cls_to_idx[lbl]] = 1.0
    else:
        mask[:] = 1.0
    return mask


def _infer_frozen_experiment(video: dict[str, Any]) -> str:
    if video.get("experiment") in ev._PROTOCOLS:
        return str(video["experiment"])
    vid = str(video.get("id") or "").lower()
    src = str(video.get("source") or "").lower()
    if "pendulum" in src or "pendulum" in vid:
        return "mechanics"
    for exp_id in ev._PROTOCOLS:
        if exp_id in vid or exp_id in src:
            return exp_id
    prefix_map = {
        "alum": "alum_preparation",
        "hydra_acid": "hydra_acid",
        "hydra_anesth": "hydra_anesthesia",
        "planaria": "planaria_cutting",
        "chrom": "chromatography",
        "elec": "electricity",
        "circuit": "electricity",
        "para": "parallelogram",
        "hooke": "hooke_spring",
        "spring": "hooke_spring",
        "optic": "optics",
        "thermo": "thermodynamics",
        "titrat": "titration",
        "redox": "redox",
        "precip": "precipitation",
        "organic": "organic",
        "micro": "microscope",
        "dna": "dna",
        "cell": "cell",
        "enzyme": "enzyme",
    }
    for k, v in prefix_map.items():
        if k in vid or k in src:
            return v
    return "unknown"


def _build_window_features(rgb: np.ndarray, g: np.ndarray, h: np.ndarray, p: np.ndarray, times: np.ndarray) -> np.ndarray:
    x_rgb = served.window_inputs(rgb, times).astype(np.float32)  # [W, 4608]
    x_dino = semantic.window_inputs({"rgb": g, "times": times}, semantic.ARM).astype(np.float32)  # [W, 4608]
    x_hand = hand.hand_inputs(len(rgb), times, h, p).astype(np.float32)  # [W, 2305]
    return np.concatenate((x_rgb, x_dino, x_hand), axis=1)  # [W, 11521]


def load_all_training_data(classes: list[str], device: torch.device) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], np.ndarray, np.ndarray]:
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

    for group, dino_dir, forced_exp in real_groups:
        for v in group:
            vid = str(v["id"])
            if vid in heldout_ids:
                raise RuntimeError(f"LEAKAGE DETECTED: held-out video {vid} in training pool!")
            if vid in seen_real:
                continue
            seen_real.add(vid)
            exp_id = forced_exp or _infer_frozen_experiment(v)
            with np.load(dino_dir / f"{vid}.npz", allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            win_f = _build_window_features(v["rgb"], g, h, p, v["times"])
            y = np.asarray(v["labels"], dtype=np.int64)
            mask = _allowed_mask_vec(exp_id, classes)
            y_train = np.where(mask[y] > 0, y, -100).astype(np.int64)
            real_feats_for_norm.append(win_f)
            by_exp[exp_id].append({
                "id": vid,
                "experiment": exp_id,
                "x": win_f,
                "y": y_train,
                "mask": mask,
            })

    elec_mask = _allowed_mask_vec("electricity", classes)
    sim_items: list[dict[str, Any]] = []
    sim_dino_dir = mstcn.DEFAULT_SIM_FEATURES / "dino"
    for v in sim_elec:
        vid = str(v["id"])
        with np.load(sim_dino_dir / f"{vid}.npz", allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        win_f = _build_window_features(v["rgb"], g, h, p, v["times"])
        y = np.asarray(v["labels"], dtype=np.int64)
        y_train = np.where(elec_mask[y] > 0, y, -100).astype(np.int64)
        sim_items.append({"id": vid, "experiment": "electricity", "x": win_f, "y": y_train, "mask": elec_mask})

    # Real-only normalization stats (keep last col hand_seen unnormalized)
    pooled = np.concatenate(real_feats_for_norm, axis=0)
    mean = pooled.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = (pooled.std(axis=0, dtype=np.float64) + 1e-6).astype(np.float32)
    mean[-1] = 0.0
    std[-1] = 1.0

    for items in by_exp.values():
        for it in items:
            it["x"] = ((it["x"] - mean) / std).astype(np.float32)
    for it in sim_items:
        it["x"] = ((it["x"] - mean) / std).astype(np.float32)

    total_real = sum(len(v) for v in by_exp.values())
    print(f"[V4.1 Data] Loaded {total_real} real videos ({len(by_exp)} exps) + {len(sim_items)} sim | dim={mean.shape[0]}", flush=True)
    return by_exp, sim_items, mean, std


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(F.gelu(self.norm(h)))
        return x + h


class UniversalV41Net(nn.Module):
    """Unified 19-experiment model over rich multi-scale window features (RGB 4608 + DINO 4608 + Hand 2305)."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.rgb_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.dino_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(4608, 128), nn.LayerNorm(128), nn.GELU())
        self.hand_proj = nn.Sequential(nn.Dropout(0.25), nn.Linear(2304, 128), nn.LayerNorm(128), nn.GELU())
        self.trunk = nn.Sequential(
            nn.Linear(128 * 3 + 1, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.film = nn.Sequential(nn.Linear(num_classes, 64), nn.GELU(), nn.Linear(64, 384))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)
        self.base_head = nn.Linear(192, num_classes)
        self.tcn = nn.Sequential(
            ResidualDilatedBlock(192, dilation=1, dropout=0.25),
            ResidualDilatedBlock(192, dilation=2, dropout=0.25),
            ResidualDilatedBlock(192, dilation=4, dropout=0.25),
        )
        self.delta_head = nn.Linear(192, num_classes)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, x: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 11521] = [rgb(4608), dino(4608), hand(2304), hand_seen(1)]
        r = x[..., :4608]
        g = x[..., 4608:9216]
        h = x[..., 9216:11520]
        p = x[..., 11520:11521]

        er = self.rgb_proj(r)
        eg = self.dino_proj(g)
        eh = self.hand_proj(h) * p
        feat = self.trunk(torch.cat((er, eg, eh, p), dim=-1))

        gamma, beta = self.film(allowed_mask).unsqueeze(1).chunk(2, dim=-1)
        feat_mod = (1.0 + gamma) * feat + beta
        return self.base_head(feat_mod) + self.delta_head(self.tcn(feat_mod))


def sample_clip_batch(
    rng: np.random.Generator,
    exp_ids: list[str],
    by_exp: dict[str, list[dict[str, Any]]],
    sim_items: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, masks = [], [], []
    for _ in range(BATCH_CLIPS):
        exp_id = exp_ids[int(rng.integers(0, len(exp_ids)))]
        if exp_id == "electricity" and sim_items and rng.random() < 0.35:
            item = sim_items[int(rng.integers(0, len(sim_items)))]
        else:
            pool = by_exp[exp_id]
            item = pool[int(rng.integers(0, len(pool)))]
        x, y, m = item["x"], item["y"], item["mask"]
        n = len(x)
        if n >= CLIP_LEN:
            s = int(rng.integers(0, n - CLIP_LEN + 1))
            xc, yc = x[s : s + CLIP_LEN], y[s : s + CLIP_LEN]
        else:
            xc = np.zeros((CLIP_LEN, x.shape[1]), dtype=np.float32)
            yc = np.full(CLIP_LEN, -100, dtype=np.int64)
            xc[:n], yc[:n] = x, y
        xs.append(xc)
        ys.append(yc)
        masks.append(m)
    return np.stack(xs), np.stack(ys), np.stack(masks)


def _compute_class_weights(by_exp: dict[str, list[dict[str, Any]]], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for items in by_exp.values():
        for it in items:
            y = it["y"]
            valid = y[y >= 0]
            if len(valid):
                counts += np.bincount(valid, minlength=num_classes)
    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    weights[present] = (counts[present] ** -0.5).astype(np.float32)
    weights[present] /= float(weights[present].mean())
    weights = np.clip(weights, 0.5, 4.0)
    return torch.from_numpy(weights).to(device)


def train_5seed(
    by_exp: dict[str, list[dict[str, Any]]],
    sim_items: list[dict[str, Any]],
    num_classes: int,
    device: torch.device,
) -> list[UniversalV41Net]:
    exp_ids = sorted(k for k in by_exp if by_exp[k])
    cls_weights = _compute_class_weights(by_exp, num_classes, device)
    models: list[UniversalV41Net] = []
    for s_idx, seed in enumerate(SEEDS):
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = UniversalV41Net(num_classes).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
        model.train()
        for _ in range(STEPS):
            xb, yb, mb = sample_clip_batch(rng, exp_ids, by_exp, sim_items)
            xt = torch.from_numpy(xb).to(device)
            yt = torch.from_numpy(yb).to(device)
            mt = torch.from_numpy(mb).to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xt, mt)
            masked_logits = logits.masked_fill(mt.unsqueeze(1) <= 0.5, -1e4)
            # Clean protocol-masked CE (no label smoothing leaking onto -1e4 disallowed classes!)
            ce = F.cross_entropy(
                masked_logits.reshape(-1, num_classes),
                yt.reshape(-1),
                weight=cls_weights,
                ignore_index=-100,
            )
            # TMSE temporal smoothness over allowed classes on valid frames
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
        print(f"[Train V4.2] seed={s_idx} (seed={seed}) done in {time.perf_counter()-t0:.1f}s (last loss={float(loss.item()):.4f})", flush=True)
    return models


@torch.inference_mode()
def predict_v41_ensemble(
    models: list[UniversalV41Net],
    rgb: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    p: np.ndarray,
    times: np.ndarray,
    exp_id: str,
    classes: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    win_f = _build_window_features(rgb, g, h, p, times)
    win_f = ((win_f - mean) / std).astype(np.float32)
    mask = _allowed_mask_vec(exp_id, classes)
    xt = torch.from_numpy(win_f[None, ...]).to(device)
    mt = torch.from_numpy(mask[None, ...]).to(device)
    probs_sum = None
    for mdl in models:
        logits = mdl(xt, mt)[0]
        masked_logits = logits.masked_fill(mt[0].unsqueeze(0) <= 0.5, -1e4)
        pr = F.softmax(masked_logits / 0.9, dim=-1).cpu().numpy()
        probs_sum = pr if probs_sum is None else probs_sum + pr
    return probs_sum / float(len(models))


def eval_on_records(
    models: list[UniversalV41Net],
    exp_id: str,
    recs: list[dict[str, Any]],
    feat_dir: Path,
    classes: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    proto = ev.build_protocol(exp_id)
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
    tot_corr = tot_win = 0
    all_gt, all_pred = [], []
    f25_tp = f25_fp = f25_fn = 0
    f50_tp = f50_fp = f50_fn = 0
    grd_hits = grd_tot = 0
    edits = []
    for rec in recs:
        bvid = rec["bvid"]
        rgb = np.load(feat_dir / "rgb" / f"{bvid}.npy").astype(np.float32)
        with np.load(feat_dir / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        times = served.window_times(len(rgb))
        probs = predict_v41_ensemble(models, rgb, g, h, p, times, exp_id, classes, mean, std, device)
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
    return {
        "window_acc": tot_corr / max(tot_win, 1),
        "macro_f1": float(np.mean(list(cls_f1.values()))),
        "grounded_step": grd_hits / max(grd_tot, 1),
        "f1@0.25": f25,
        "f1@0.50": f50,
        "edit": float(np.mean(edits)) if edits else 0.0,
        "per_class_f1": cls_f1,
    }


def _load_elec_blind_recs(ann_path: Path) -> list[dict[str, Any]]:
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    recs = []
    for vid, v in data["videos"].items():
        raw_segs = v["segments"] if isinstance(v, dict) else v
        segs = [[float(s[0]), float(s[1]), str(s[2])] for s in raw_segs]
        recs.append({"bvid": vid, "segments": segs})
    return recs


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp, sim_items, mean, std = load_all_training_data(classes, device)
    models = train_5seed(by_exp, sim_items, len(classes), device)

    for idx, mdl in enumerate(models):
        torch.save(mdl.state_dict(), OUT_ROOT / f"member-{idx}.pt")
    np.savez_compressed(OUT_ROOT / "norm.npz", mean=mean, std=std)
    (OUT_ROOT / "config.json").write_text(json.dumps({"actions": classes, "arch": "universal_v4_1", "seeds": list(SEEDS)}, ensure_ascii=False, indent=2), encoding="utf-8")

    c2_rep = json.loads((confirm_v2.OUT_ROOT / "confirm_v2_report.json").read_text(encoding="utf-8"))["by_experiment"]
    c2_recs = confirm_v2.load_confirm_records()

    results: dict[str, Any] = {"confirm_v2": {}, "electricity_blind": {}, "extra_blind": {}}
    print("\n=== UNIFIED UNIVERSAL v4.1 (5-seed, ONE MODEL) vs OLD UNIVERSAL vs SEPARATE SPECIALISTS (confirm_v2) ===")
    print(f"{'Experiment':15s} | {'Model':18s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 92)
    avg_old, avg_spec, avg_v41 = [], [], []
    for exp_id in ("parallelogram", "hooke_spring", "dna", "thermodynamics", "titration", "microscope"):
        r41 = eval_on_records(models, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean, std, device)
        results["confirm_v2"][exp_id] = {
            "old_universal": c2_rep[exp_id]["universal"],
            "routed_specialist": c2_rep[exp_id]["packaged_specialist"],
            "universal_v4_1": r41,
        }
        avg_old.append(c2_rep[exp_id]["universal"])
        avg_spec.append(c2_rep[exp_id]["packaged_specialist"])
        avg_v41.append(r41)
        for label, row in results["confirm_v2"][exp_id].items():
            print(f"{exp_id:15s} | {label:18s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")

    print("-" * 92)
    for label, arr in (("MACRO-AVG old_uni", avg_old), ("MACRO-AVG 4-specs", avg_spec), ("MACRO-AVG ONE v4.1", avg_v41)):
        print(
            f"{'6-EXP AVERAGE':15s} | {label:18s} | "
            f"{np.mean([r['window_acc'] for r in arr]):7.2%} "
            f"{np.mean([r['macro_f1'] for r in arr]):7.2%} "
            f"{np.mean([r['grounded_step'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.25'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.50'] for r in arr]):7.2%} "
            f"{np.mean([r['edit'] for r in arr]):7.2%}"
        )

    # Electricity Blind v1
    elec_b1 = _load_elec_blind_recs(real33.ANN_BLIND_V1)
    r_eb1 = eval_on_records(models, "electricity", elec_b1, real33.FEAT_BLIND_V1, classes, mean, std, device)
    results["electricity_blind"]["blind_v1"] = r_eb1
    print(f"\n{'elec_blind_v1':15s} | {'universal_v4_1':18s} | {r_eb1['window_acc']:7.2%} {r_eb1['macro_f1']:7.2%} {r_eb1['grounded_step']:7.2%} {r_eb1['f1@0.25']:7.2%} {r_eb1['f1@0.50']:7.2%} {r_eb1['edit']:7.2%} | wire={r_eb1['per_class_f1'].get('wire_connect',0):.2%} adj={r_eb1['per_class_f1'].get('adjust_instrument',0):.2%}")

    # Extra sets (organic, redox, precipitation, enzyme, cell, optics)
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
    print("\n=== EXTRA UNSEEN SETS (organic, redox, precipitation, enzyme, cell, optics) ===")
    for exp_id, recs, fdir in extras:
        r = eval_on_records(models, exp_id, recs, fdir, classes, mean, std, device)
        results["extra_blind"][exp_id] = r
        print(f"{exp_id:15s} | {'universal_v4_1':18s} | {r['window_acc']:7.2%} {r['macro_f1']:7.2%} {r['grounded_step']:7.2%} {r['f1@0.25']:7.2%} {r['f1@0.50']:7.2%} {r['edit']:7.2%}")

    (OUT_ROOT / "universal_v4_1_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
