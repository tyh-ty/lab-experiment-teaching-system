"""Paired experiment (Codex #1 pick): Raw pre-fill hand-box kinematics residual head on frozen Universal v4.3.
Compares on identical covered videos (74 frozen base + 33 electricity real -> Electricity Blind v1 + 16 frozen holdout):
  - Arm 0 (frozen_v43):    Frozen Universal v4.3 seed-0 baseline
  - Arm 1 (coverage_ctrl): Frozen v4.3 + tiny zero-init residual MLP (32 hidden) using ONLY hand presence & valid-pair coverage
  - Arm 2 (hand_motion):   Frozen v4.3 + identical residual MLP using full 1s & 3s trailing hand-box kinematics (vx, vy, speed, d_log_area, path, net_disp)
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

import ablate_universal_v43 as ab43
import experiment_evaluation as ev
import predict_universal_video as served
import run_real33_experiment as real33
import temporal_viterbi_eval as tve
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import universal_v4_serving as u4s

FPS = 5.0
FROZEN_BOXES = ROOT / "output/hand-crop-20261102/boxes"
REAL33_BOXES = real33.FEAT_REAL33 / "boxes"
BLIND1_BOXES = real33.FEAT_BLIND_V1 / "boxes"
OUT_ROOT = ROOT / "output/v43-hand-motion-exp-20261129"
SEED = 20261102


def compute_hand_kinematics(raw_boxes: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute trailing 1s & 3s hand-box kinematics from RAW pre-fill [N, 4] boxes (NaN where undetected).
    Returns:
      motion_feats:   [W, 16] float32 (full kinematics + coverage)
      coverage_feats: [W, 4]  float32 (presence & valid-pair coverage only)
      has_valid_pair: [W]     bool    (True if at least 1 valid pair in trailing 3s)
    """
    n = len(raw_boxes)
    valid = np.all(np.isfinite(raw_boxes), axis=1)
    cx = np.where(valid, 0.5 * (raw_boxes[:, 0] + raw_boxes[:, 2]), np.nan)
    cy = np.where(valid, 0.5 * (raw_boxes[:, 1] + raw_boxes[:, 3]), np.nan)
    area = np.where(
        valid,
        np.maximum((raw_boxes[:, 2] - raw_boxes[:, 0]) * (raw_boxes[:, 3] - raw_boxes[:, 1]), 1e-4),
        np.nan,
    )
    log_area = np.where(valid, np.log(area), np.nan)

    # Identify valid consecutive detected pairs without bridging across missing detections (dt <= 0.6s allows SEARCH_EVERY=2)
    pair_valid = np.zeros(n, dtype=bool)
    vx = np.zeros(n, dtype=np.float32)
    vy = np.zeros(n, dtype=np.float32)
    spd = np.zeros(n, dtype=np.float32)
    dla = np.zeros(n, dtype=np.float32)
    step_dist = np.zeros(n, dtype=np.float32)

    last_valid = -1
    for i in range(n):
        if not valid[i]:
            continue
        if last_valid >= 0 and (i - last_valid) <= 3:
            dt = float(i - last_valid) / FPS
            dx = float(cx[i] - cx[last_valid])
            dy = float(cy[i] - cy[last_valid])
            pair_valid[i] = True
            vx[i] = dx / dt
            vy[i] = dy / dt
            spd[i] = float(np.hypot(dx, dy)) / dt
            dla[i] = float(log_area[i] - log_area[last_valid]) / dt
            step_dist[i] = float(np.hypot(dx, dy))
        last_valid = i

    w = len(times)
    motion = np.zeros((w, 16), dtype=np.float32)
    cov = np.zeros((w, 4), dtype=np.float32)
    has_pair = np.zeros(w, dtype=bool)

    for wi, t in enumerate(times):
        end_idx = int(np.clip(round(float(t) * FPS), 0, n - 1)) + 1
        col_m = 0
        col_c = 0
        for win_s in (1.0, 3.0):
            win_frames = max(2, int(round(win_s * FPS)))
            start_idx = max(0, end_idx - win_frames)
            sl = slice(start_idx, end_idx)
            n_win = max(1, end_idx - start_idx)
            pres_frac = float(valid[sl].sum()) / n_win
            pv = pair_valid[sl]
            n_pairs = int(pv.sum())
            pair_frac = float(n_pairs) / n_win
            cov[wi, col_c] = pres_frac
            cov[wi, col_c + 1] = pair_frac
            col_c += 2

            if n_pairs > 0:
                m_vx = float(vx[sl][pv].mean())
                m_vy = float(vy[sl][pv].mean())
                m_spd = float(spd[sl][pv].mean())
                m_dla = float(np.abs(dla[sl][pv]).mean())
                path_len = float(step_dist[sl][pv].sum())
                valid_idxs = np.flatnonzero(valid[sl]) + start_idx
                net_disp = float(np.hypot(cx[valid_idxs[-1]] - cx[valid_idxs[0]], cy[valid_idxs[-1]] - cy[valid_idxs[0]])) if len(valid_idxs) >= 2 else 0.0
                if win_s == 3.0:
                    has_pair[wi] = True
            else:
                m_vx = m_vy = m_spd = m_dla = path_len = net_disp = 0.0
            motion[wi, col_m : col_m + 8] = [m_vx, m_vy, m_spd, m_dla, path_len, net_disp, pres_frac, pair_frac]
            col_m += 8
    return motion, cov, has_pair


class ResidualMotionHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.GELU(), nn.Linear(32, num_classes))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self.net(f) * gate.unsqueeze(-1)


@torch.inference_mode()
def precompute_frozen_v43_logits(
    model: u4s.UniversalV4Net,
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
    win_f = v4._build_window_features(rgb, g, h, p, times)
    win_f = ((win_f - mean) / std).astype(np.float32)
    mask = v4._allowed_mask_vec(exp_id, classes)
    xt = torch.from_numpy(win_f[None, ...]).to(device)
    mt = torch.from_numpy(mask[None, ...]).to(device)
    return model(xt, mt)[0].cpu().numpy().astype(np.float32)


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, classes, mean, std, _ = u4s.load_universal_v4(u4s.DEFAULT_V4_DIR, device)
    v43_s0 = models[0]  # Freeze seed 0 per Codex spec

    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        ann_train, ann_test, pend_train, _ = elec_round.load_frozen_dataset(backbone, device)
        elec_real_train, _ = elec_round.load_new_electricity_dataset(
            real33.ANN_REAL33, real33.FEAT_REAL33, backbone, device
        )
    finally:
        backbone.release()

    def _prepare(videos: list[dict[str, Any]], dino_dir: Path, box_dir: Path, forced_exp: str | None = None) -> list[dict[str, Any]]:
        out = []
        for v in videos:
            vid = str(v["id"])
            bp = box_dir / f"{vid}.npy"
            dp = dino_dir / f"{vid}.npz"
            if not (bp.is_file() and dp.is_file()):
                continue
            raw_b = np.load(bp).astype(np.float32)
            with np.load(dp, allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            if len(raw_b) != len(v["rgb"]):
                continue
            exp_id = forced_exp or v4._infer_frozen_experiment(v)
            times = v["times"]
            mot, cov, has_p = compute_hand_kinematics(raw_b, times)
            logits = precompute_frozen_v43_logits(v43_s0, v["rgb"], g, h, p, times, exp_id, classes, mean, std, device)
            mask = v4._allowed_mask_vec(exp_id, classes)
            y = np.asarray(v["labels"], dtype=np.int64)
            y_train = np.where(mask[y] > 0, y, -100).astype(np.int64)
            out.append({
                "id": vid, "experiment": exp_id, "times": times, "logits": logits,
                "motion": mot, "cov": cov, "has_pair": has_p.astype(np.float32),
                "mask": mask, "y": y_train, "y_raw": y,
            })
        return out

    train_items = (
        _prepare(ann_train + pend_train, elec_round.FROZEN_DINO_FEATURES, FROZEN_BOXES)
        + _prepare(elec_real_train, real33.FEAT_REAL33 / "dino", REAL33_BOXES, forced_exp="electricity")
    )
    holdout_items = _prepare(ann_test, elec_round.FROZEN_DINO_FEATURES, FROZEN_BOXES)

    # Electricity Blind v1 (5 videos)
    elec_b1_recs = v4._load_elec_blind_recs(real33.ANN_BLIND_V1)
    elec_b1_items = []
    for rec in elec_b1_recs:
        vid = rec["bvid"]
        rgb = np.load(real33.FEAT_BLIND_V1 / "rgb" / f"{vid}.npy").astype(np.float32)
        raw_b = np.load(BLIND1_BOXES / f"{vid}.npy").astype(np.float32)
        with np.load(real33.FEAT_BLIND_V1 / "dino" / f"{vid}.npz", allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        times = served.window_times(len(rgb))
        mot, cov, has_p = compute_hand_kinematics(raw_b, times)
        logits = precompute_frozen_v43_logits(v43_s0, rgb, g, h, p, times, "electricity", classes, mean, std, device)
        elec_b1_items.append({
            "id": vid, "experiment": "electricity", "times": times, "logits": logits,
            "motion": mot, "cov": cov, "has_pair": has_p.astype(np.float32),
            "mask": v4._allowed_mask_vec("electricity", classes), "segments": rec["segments"],
        })

    # Coverage audit
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in train_items:
        by_exp[it["experiment"]].append(it)
    print(f"[Coverage] Covered train={len(train_items)} ({len(by_exp)} exps), frozen_holdout={len(holdout_items)}, elec_blind_v1={len(elec_b1_items)}", flush=True)
    for exp_id in ("electricity", "parallelogram", "hooke_spring", "dna", "titration", "microscope"):
        if exp_id in by_exp:
            pf = float(np.mean([it["has_pair"].mean() for it in by_exp[exp_id]]))
            print(f"  {exp_id:15s}: n={len(by_exp[exp_id]):2d}  valid_pair_3s_coverage={pf:.1%}", flush=True)

    # Normalize motion & cov features from train_items
    mot_all = np.concatenate([it["motion"] for it in train_items], axis=0)
    mot_mu, mot_sd = mot_all.mean(0).astype(np.float32), (mot_all.std(0) + 1e-6).astype(np.float32)
    cov_all = np.concatenate([it["cov"] for it in train_items], axis=0)
    cov_mu, cov_sd = cov_all.mean(0).astype(np.float32), (cov_all.std(0) + 1e-6).astype(np.float32)
    for grp in (train_items, holdout_items, elec_b1_items):
        for it in grp:
            it["motion"] = ((it["motion"] - mot_mu) / mot_sd).astype(np.float32)
            it["cov"] = ((it["cov"] - cov_mu) / cov_sd).astype(np.float32)

    cls_weights = v4._compute_class_weights(by_exp, len(classes), device)
    exp_ids = sorted(by_exp.keys())

    def _train_head(feat_key: str, in_dim: int) -> ResidualMotionHead:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        head = ResidualMotionHead(in_dim, len(classes)).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1000)
        head.train()
        for _ in range(1000):
            ls, fs, gs, ms, ys = [], [], [], [], []
            for _ in range(8):
                eid = exp_ids[int(rng.integers(0, len(exp_ids)))]
                it = by_exp[eid][int(rng.integers(0, len(by_exp[eid])))]
                n = len(it["logits"])
                s = int(rng.integers(0, max(1, n - 64 + 1))) if n > 64 else 0
                e = min(n, s + 64)
                L = e - s
                ls.append(it["logits"][s:e])
                fs.append(it[feat_key][s:e])
                gs.append(it["has_pair"][s:e])
                ms.append(np.repeat(it["mask"][None, :], L, axis=0))
                ys.append(it["y"][s:e])
            lt = torch.from_numpy(np.concatenate(ls)).to(device)
            ft = torch.from_numpy(np.concatenate(fs)).to(device)
            gt = torch.from_numpy(np.concatenate(gs)).to(device)
            mt = torch.from_numpy(np.concatenate(ms)).to(device)
            yt = torch.from_numpy(np.concatenate(ys)).to(device)
            opt.zero_grad(set_to_none=True)
            out_logits = lt + head(ft, gt)
            masked = out_logits.masked_fill(mt <= 0.5, -1e4)
            loss = F.cross_entropy(masked, yt, weight=cls_weights, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
        head.eval()
        return head

    head_cov = _train_head("cov", 4)
    head_mot = _train_head("motion", 16)

    @torch.inference_mode()
    def _eval_elec(head: ResidualMotionHead | None, feat_key: str | None) -> dict[str, float]:
        proto = ev.build_protocol("electricity")
        allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
        vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
        tot_corr = tot_win = grd_hits = grd_tot = 0
        tp_a = fp_a = fn_a = tp_w = fp_w = fn_w = 0
        f50_tp = f50_fp = f50_fn = 0
        for it in elec_b1_items:
            lt = torch.from_numpy(it["logits"]).to(device)
            if head is not None and feat_key is not None:
                lt = lt + head(torch.from_numpy(it[feat_key]).to(device), torch.from_numpy(it["has_pair"]).to(device))
            mt = torch.from_numpy(it["mask"]).to(device)
            probs = F.softmax(lt.masked_fill(mt <= 0.5, -1e4) / 0.9, dim=-1).cpu().numpy()
            obs = served.recognize(probs, it["times"], classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
            gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in it["segments"]]
            pr_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]
            for t in it["times"]:
                gl = next((s["label"] for s in gt_segs if s["start"] <= t < s["end"]), "background")
                pl = next((s["label"] for s in pr_segs if s["start"] <= t < s["end"]), "background")
                tot_corr += int(gl == pl); tot_win += 1
                if gl == "adjust_instrument" and pl == "adjust_instrument": tp_a += 1
                elif gl != "adjust_instrument" and pl == "adjust_instrument": fp_a += 1
                elif gl == "adjust_instrument" and pl != "adjust_instrument": fn_a += 1
                if gl == "wire_connect" and pl == "wire_connect": tp_w += 1
                elif gl != "wire_connect" and pl == "wire_connect": fp_w += 1
                elif gl == "wire_connect" and pl != "wire_connect": fn_w += 1
            f1s = tve.segment_f1_at_tiou(pr_segs, gt_segs, thresholds=(0.50,))
            f50_tp += f1s[0.50]["tp"]; f50_fp += f1s[0.50]["fp"]; f50_fn += f1s[0.50]["fn"]
            sm = tve.time_grounded_step_metrics(pr_segs, gt_segs, proto)
            grd_hits += sm["grounded"]["hit"] + sm["grounded"]["reject"]
            grd_tot += len(proto["steps"])
        adj_p = tp_a / max(tp_a + fp_a, 1)
        adj_r = tp_a / max(tp_a + fn_a, 1)
        adj_f1 = (2 * tp_a) / max(2 * tp_a + fp_a + fn_a, 1)
        wire_f1 = (2 * tp_w) / max(2 * tp_w + fp_w + fn_w, 1)
        f50 = (2 * f50_tp) / max(2 * f50_tp + f50_fp + f50_fn, 1)
        return {"win_acc": tot_corr / max(tot_win, 1), "grd": grd_hits / max(grd_tot, 1), "f50": f50, "wire_f1": wire_f1, "adj_p": adj_p, "adj_r": adj_r, "adj_f1": adj_f1}

    @torch.inference_mode()
    def _eval_holdout(head: ResidualMotionHead | None, feat_key: str | None) -> float:
        corr = tot = 0
        for it in holdout_items:
            lt = torch.from_numpy(it["logits"]).to(device)
            if head is not None and feat_key is not None:
                lt = lt + head(torch.from_numpy(it[feat_key]).to(device), torch.from_numpy(it["has_pair"]).to(device))
            mt = torch.from_numpy(it["mask"]).to(device)
            pred = lt.masked_fill(mt <= 0.5, -1e4).argmax(-1).cpu().numpy()
            valid = it["y"] >= 0
            corr += int((pred[valid] == it["y"][valid]).sum())
            tot += int(valid.sum())
        return corr / max(tot, 1)

    print("\n=== PAIRED HAND-BOX KINEMATICS ABLATION ON FROZEN UNIVERSAL v4.3 (seed 0) ===")
    print(f"{'Arm':15s} | {'HoldoutAcc':>10s} | {'ElecAcc':>7s} {'GrdStp':>7s} {'F1@.50':>7s} {'WireF1':>7s} | {'AdjP/R/F1':>18s}")
    print("-" * 88)
    for name, hd, fk in (("0_frozen_v43", None, None), ("1_coverage_ctrl", head_cov, "cov"), ("2_hand_motion", head_mot, "motion")):
        h_acc = _eval_holdout(hd, fk)
        er = _eval_elec(hd, fk)
        print(f"{name:15s} | {h_acc:10.2%} | {er['win_acc']:7.2%} {er['grd']:7.2%} {er['f50']:7.2%} {er['wire_f1']:7.2%} | {er['adj_p']:5.1%}/{er['adj_r']:5.1%}/{er['adj_f1']:5.1%}", flush=True)


if __name__ == "__main__":
    main()
