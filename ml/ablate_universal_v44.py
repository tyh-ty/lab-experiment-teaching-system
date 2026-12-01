"""Universal v4.4 matched 1-seed ablation on cached features:
  - Arm 0 (v43_ctrl):  Exact v4.3 control (d=1..16, full-coverage, counts^-0.5 [0.5, 4.0])
  - Arm 1 (soft_wt):   Softer class weights (counts^-0.25 [0.7, 2.0]) to fix DNA filter over-prediction
  - Arm 2 (boundary):  v4.3 + training-only Boundary Transition Head (0.1 * weighted_BCE, pos_weight<=10)
  - Arm 3 (elec_kd):   v4.3 + Frozen Real33 Electricity Teacher KL Distillation (0.25 * T^2 * KL, T=2)
All arms share identical seed, clip draws, optimizer budget, and zero extra inference cost.
"""

from __future__ import annotations

import json
import sys
import time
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

import ablate_universal_v43 as ab43
import experiment_evaluation as ev
import predict_universal_video as served
import run_confirm_v2 as confirm_v2
import run_real33_experiment as real33
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import train_universal_v43 as v43

OUT_ROOT = ROOT / "output/universal-v4.4-ablation-20261128"
ELEC_SPEC_DIR = ROOT / "backend/models/electricity-real33-b3d400-joint"
DILATIONS = (1, 2, 4, 8, 16)
CLIP_LEN = 192
SUP_LEN = 64
PAD_SIDE = 64
BATCH_CLIPS = 8
STEPS = 1200
LR = 3e-4
WD = 1e-2
TMSE_WEIGHT = 0.15
SEED = 20261102


class UniversalV44Net(nn.Module):
    def __init__(self, num_classes: int, dilations: tuple[int, ...] = DILATIONS, with_boundary: bool = False) -> None:
        super().__init__()
        self.with_boundary = with_boundary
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
        self.tcn = nn.Sequential(*[v4.ResidualDilatedBlock(192, dilation=d, dropout=0.25) for d in dilations])
        self.delta_head = nn.Linear(192, num_classes)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        if with_boundary:
            self.boundary_head = nn.Linear(192, 1)

    def forward(self, x: torch.Tensor, allowed_mask: torch.Tensor, return_boundary: bool = False):
        r = x[..., :4608]
        g = x[..., 4608:9216]
        h = x[..., 9216:11520]
        p = x[..., 11520:11521]
        feat = self.trunk(torch.cat((self.rgb_proj(r), self.dino_proj(g), self.hand_proj(h) * p, p), dim=-1))
        gamma, beta = self.film(allowed_mask).unsqueeze(1).chunk(2, dim=-1)
        feat_mod = (1.0 + gamma) * feat + beta
        seq = self.tcn(feat_mod)
        logits = self.base_head(feat_mod) + self.delta_head(seq)
        if return_boundary and self.with_boundary:
            return logits, self.boundary_head(seq).squeeze(-1)
        return logits


@torch.inference_mode()
def cache_real33_teacher_probs(
    elec_items: list[dict[str, Any]],
    classes: list[str],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Compute frozen Real33 pre-Viterbi probabilities for each real electricity training video."""
    cache_path = OUT_ROOT / "real33_teacher_probs.npz"
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as z:
            if len(z.files) >= 20:
                return {k: z[k].astype(np.float32) for k in z.files}

    import train_universal_electricity_round as elec_round

    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        elec_real_train, _ = elec_round.load_new_electricity_dataset(
            real33.ANN_REAL33, real33.FEAT_REAL33, backbone, device
        )
    finally:
        backbone.release()
    vid_by_id = {str(v["id"]): v for v in elec_real_train}

    v3_m, v3_actions = served.load_members(ELEC_SPEC_DIR / "universal-v3", device)
    tcn_m, tcn_actions, _ = served.load_mstcn2_members(ELEC_SPEC_DIR / "mstcn2-dino-hand-rgb", device)
    assert v3_actions == tcn_actions == classes

    elec_mask = v4._allowed_mask_vec("electricity", classes)
    allowed_bool = elec_mask > 0.5
    teacher_map: dict[str, np.ndarray] = {}

    import train_hand_context_model as hand

    for it in elec_items:
        vid = it["id"]
        v_raw = vid_by_id.get(vid)
        dino_p = real33.FEAT_REAL33 / "dino" / f"{vid}.npz"
        if v_raw is None or not dino_p.is_file():
            continue
        rgb = v_raw["rgb"]
        times = v_raw["times"]
        with np.load(dino_p, allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        x_v3 = served.window_inputs(rgb, times)
        p_v3 = np.mean(
            [m(torch.from_numpy((x_v3 - mu) / sd).to(device)).softmax(1).cpu().numpy() for m, mu, sd in v3_m],
            axis=0,
        )
        p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=ELEC_SPEC_DIR / "dino-candidate")
        p_base, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
        p_tcn = served.predict_mstcn2(rgb, g, h, p, times, tcn_m, device)
        probs = (0.20 * p_tcn + 0.80 * p_base).astype(np.float32)
        if len(probs) != len(it["x"]):
            raise RuntimeError(f"Teacher length mismatch for {vid}: {len(probs)} vs {len(it['x'])}")
        probs[:, ~allowed_bool] = 0.0
        probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-8)
        teacher_map[vid] = probs

    if len(teacher_map) < 20:
        raise RuntimeError(f"Expected >=20 Real33 teacher videos, got {len(teacher_map)}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **teacher_map)
    print(f"[Teacher] Cached Real33 pre-Viterbi probs for {len(teacher_map)}/{len(elec_items)} real electricity train videos", flush=True)
    return teacher_map


def compute_weights(by_exp: dict[str, list[dict[str, Any]]], num_classes: int, device: torch.device, *, soft: bool) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for items in by_exp.values():
        for it in items:
            valid = it["y"][it["y"] >= 0]
            if len(valid):
                counts += np.bincount(valid, minlength=num_classes)
    weights = np.ones(num_classes, dtype=np.float32)
    present = counts > 0
    power = -0.25 if soft else -0.50
    lo, hi = (0.7, 2.0) if soft else (0.5, 4.0)
    weights[present] = (counts[present] ** power).astype(np.float32)
    weights[present] /= float(weights[present].mean())
    return torch.from_numpy(np.clip(weights, lo, hi)).to(device)


def compute_boundary_pos_weight(by_exp: dict[str, list[dict[str, Any]]]) -> float:
    pos = neg = 0
    for items in by_exp.values():
        for it in items:
            y = it["y"]
            valid = (y[1:] >= 0) & (y[:-1] >= 0)
            chg = valid & (y[1:] != y[:-1])
            pos += int(chg.sum())
            neg += int(valid.sum()) - int(chg.sum())
    return float(min(10.0, neg / max(pos, 1)))


def sample_batch_with_teacher(
    rng: np.random.Generator,
    exp_ids: list[str],
    by_exp: dict[str, list[dict[str, Any]]],
    sim_items: list[dict[str, Any]],
    teacher_map: dict[str, np.ndarray],
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, masks, t_probs, t_has = [], [], [], [], []
    for _ in range(BATCH_CLIPS):
        exp_id = exp_ids[int(rng.integers(0, len(exp_ids)))]
        is_sim = exp_id == "electricity" and bool(sim_items) and (rng.random() < 0.35)
        item = sim_items[int(rng.integers(0, len(sim_items)))] if is_sim else by_exp[exp_id][int(rng.integers(0, len(by_exp[exp_id])))]
        x, y, m = item["x"], item["y"], item["mask"]
        n = len(x)
        sup_start = int(rng.integers(0, max(1, n - SUP_LEN + 1))) if n > SUP_LEN else 0
        ctx_start = sup_start - PAD_SIDE
        ctx_end = ctx_start + CLIP_LEN

        xc = np.zeros((CLIP_LEN, x.shape[1]), dtype=np.float32)
        yc = np.full(CLIP_LEN, -100, dtype=np.int64)
        tp = np.zeros((CLIP_LEN, num_classes), dtype=np.float32)
        th = np.zeros(CLIP_LEN, dtype=np.float32)

        src_s, src_e = max(0, ctx_start), min(n, ctx_end)
        dst_s = src_s - ctx_start
        xc[dst_s : dst_s + (src_e - src_s)] = x[src_s:src_e]

        sup_src_s, sup_src_e = sup_start, min(n, sup_start + SUP_LEN)
        sup_len_eff = sup_src_e - sup_src_s
        yc[PAD_SIDE : PAD_SIDE + sup_len_eff] = y[sup_src_s:sup_src_e]

        if (not is_sim) and item["id"] in teacher_map:
            tp[PAD_SIDE : PAD_SIDE + sup_len_eff] = teacher_map[item["id"]][sup_src_s:sup_src_e]
            th[PAD_SIDE : PAD_SIDE + sup_len_eff] = (y[sup_src_s:sup_src_e] >= 0).astype(np.float32)

        xs.append(xc); ys.append(yc); masks.append(m); t_probs.append(tp); t_has.append(th)
    return np.stack(xs), np.stack(ys), np.stack(masks), np.stack(t_probs), np.stack(t_has)


def train_arm(
    name: str,
    by_exp: dict[str, list[dict[str, Any]]],
    sim_items: list[dict[str, Any]],
    teacher_map: dict[str, np.ndarray],
    classes: list[str],
    pos_weight_val: float,
    device: torch.device,
    *,
    soft_wt: bool = False,
    with_boundary: bool = False,
    with_elec_kd: bool = False,
) -> UniversalV44Net:
    exp_ids = sorted(k for k in by_exp if by_exp[k])
    cls_weights = compute_weights(by_exp, len(classes), device, soft=soft_wt)
    pos_w = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    model = UniversalV44Net(len(classes), dilations=DILATIONS, with_boundary=with_boundary).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)

    t0 = time.perf_counter()
    model.train()
    for _ in range(STEPS):
        xb, yb, mb, tpb, thb = sample_batch_with_teacher(rng, exp_ids, by_exp, sim_items, teacher_map, len(classes))
        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).to(device)
        mt = torch.from_numpy(mb).to(device)

        opt.zero_grad(set_to_none=True)
        if with_boundary:
            logits, b_logits = model(xt, mt, return_boundary=True)
        else:
            logits = model(xt, mt)
            b_logits = None

        masked_logits = logits.masked_fill(mt.unsqueeze(1) <= 0.5, -1e4)
        ce = F.cross_entropy(masked_logits.reshape(-1, len(classes)), yt.reshape(-1), weight=cls_weights, ignore_index=-100)

        logp = F.log_softmax(masked_logits, dim=-1)
        diff = torch.clamp(logp[:, 1:, :] - logp[:, :-1, :], min=-4.0, max=4.0)
        valid_pair = ((yt[:, 1:] != -100) & (yt[:, :-1] != -100)).float().unsqueeze(-1)
        allowed_f = (mt.unsqueeze(1) > 0.5).float()
        tmse = ((diff ** 2) * valid_pair * allowed_f).sum() / (valid_pair * allowed_f).sum().clamp_min(1.0)
        loss = ce + TMSE_WEIGHT * tmse

        if with_boundary and b_logits is not None:
            # Predict transitions between adjacent valid supervised windows (strictly interior to supervised span)
            vp = (yt[:, 1:] >= 0) & (yt[:, :-1] >= 0)
            if vp.any():
                b_tgt = (yt[:, 1:] != yt[:, :-1]).float()
                b_pred = b_logits[:, 1:]
                bce = F.binary_cross_entropy_with_logits(b_pred[vp], b_tgt[vp], pos_weight=pos_w)
                loss = loss + 0.10 * bce

        if with_elec_kd:
            tht = torch.from_numpy(thb).to(device)
            if tht.sum() > 0:
                tpt = torch.from_numpy(tpb).to(device)
                T = 2.0
                # Tempered teacher probs over allowed labels
                t_soft = (tpt.clamp_min(1e-6) ** (1.0 / T)) * allowed_f
                t_soft = t_soft / t_soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                s_logp = F.log_softmax(masked_logits / T, dim=-1)
                kl_per_win = (t_soft * (t_soft.clamp_min(1e-8).log() - s_logp) * allowed_f).sum(dim=-1)
                kd_loss = (kl_per_win * tht).sum() / tht.sum().clamp_min(1.0)
                loss = loss + (0.25 * (T * T)) * kd_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    print(f"[Arm {name:10s}] done in {time.perf_counter()-t0:.1f}s (last loss={float(loss.item()):.4f})", flush=True)
    return model


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp, sim_items, mean, std = v4.load_all_training_data(classes, device)
    teacher_map = cache_real33_teacher_probs(by_exp["electricity"], classes, device)
    pos_w = compute_boundary_pos_weight(by_exp)
    print(f"[V4.4] Boundary pos_weight={pos_w:.2f}", flush=True)

    w1_recs = w1.load_wave1_records()
    w2_recs = w2.load_wave2_records()
    w3_by = w3.load_wave3_records()
    dev_sets = {
        "parallelogram": ([r for r in w1_recs if r["experiment"] == "parallelogram" and r["split"] == "blind"], w1.FEAT_DIR),
        "hooke_spring": ([r for r in w1_recs if r["experiment"] == "hooke_spring" and r["split"] == "blind"], w1.FEAT_DIR),
        "dna": ([r for r in w2_recs if r["experiment"] == "dna" and r["split"] == "blind"], w2.FEAT_DIR),
        "thermodynamics": ([r for r in w2_recs if r["experiment"] == "thermodynamics" and r["split"] == "blind"], w2.FEAT_DIR),
        "titration": ([r for r in w2_recs if r["experiment"] == "titration" and r["split"] == "blind"], w2.FEAT_DIR),
        "microscope": ([r for r in w3_by["microscope"] if r["split"] == "blind"], w3.FEAT_DIR),
    }
    c2_recs = confirm_v2.load_confirm_records()
    elec_b1 = v4._load_elec_blind_recs(real33.ANN_BLIND_V1)

    arms = (
        ("elec_kd", False, False, True),
        ("soft_kd", True, False, True),
    )

    summary: dict[str, Any] = {}
    print("\n=== UNIVERSAL v4.4 MATCHED 1-SEED ABLATION ===")
    print(f"{'Arm':10s} | {'Dev Grd':>7s} {'Dev F50':>7s} | {'C2 Grd':>7s} {'C2 F50':>7s} {'C2 Ed':>6s} | {'DNA Acc':>7s} {'HookF50':>7s} | {'ElecWire':>8s} {'AdjP/R/F1':>17s}")
    print("-" * 110)
    for name, sw, wb, kd in arms:
        mdl = train_arm(name, by_exp, sim_items, teacher_map, classes, pos_w, device, soft_wt=sw, with_boundary=wb, with_elec_kd=kd)
        dev_res = {e: ab43.eval_arm_metrics(mdl, e, recs, fdir, classes, mean, std, device) for e, (recs, fdir) in dev_sets.items()}
        c2_res = {e: ab43.eval_arm_metrics(mdl, e, c2_recs[e], confirm_v2.FEAT_DIR, classes, mean, std, device) for e in dev_sets}
        eb1 = ab43.eval_arm_metrics(mdl, "electricity", elec_b1, real33.FEAT_BLIND_V1, classes, mean, std, device)

        d_grd = float(np.mean([r["grounded_step"] for r in dev_res.values()]))
        d_f50 = float(np.mean([r["f1@0.50"] for r in dev_res.values()]))
        c_grd = float(np.mean([r["grounded_step"] for r in c2_res.values()]))
        c_f50 = float(np.mean([r["f1@0.50"] for r in c2_res.values()]))
        c_ed = float(np.mean([r["edit"] for r in c2_res.values()]))
        dna_acc = c2_res["dna"]["window_acc"]
        hook_f50 = c2_res["hooke_spring"]["f1@0.50"]
        wire_f1 = eb1["per_class_f1"].get("wire_connect", 0.0)
        adj_f1 = eb1["per_class_f1"].get("adjust_instrument", 0.0)
        adj_p, adj_r = eb1.get("adj_prec", 0.0), eb1.get("adj_rec", 0.0)

        print(f"{name:10s} | {d_grd:7.2%} {d_f50:7.2%} | {c_grd:7.2%} {c_f50:7.2%} {c_ed:6.2%} | {dna_acc:7.2%} {hook_f50:7.2%} | {wire_f1:8.2%} {adj_p:5.1%}/{adj_r:5.1%}/{adj_f1:5.1%}", flush=True)
        summary[name] = {
            "dev_macro": {"grounded_step": d_grd, "f1@0.50": d_f50},
            "confirm_v2_macro": {"grounded_step": c_grd, "f1@0.50": c_f50, "edit": c_ed},
            "dna_c2_acc": dna_acc,
            "hooke_c2_f50": hook_f50,
            "elec_blind_v1": {"window_acc": eb1["window_acc"], "grounded_step": eb1["grounded_step"], "wire_f1": wire_f1, "adj_prec": adj_p, "adj_rec": adj_r, "adj_f1": adj_f1},
            "c2_by_exp": c2_res,
        }
    (OUT_ROOT / "ablation_v44_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
