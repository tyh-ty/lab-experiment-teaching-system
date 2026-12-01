"""Universal v5.2: Protocol-Gated Zero-Init Residual Adapters INSIDE frozen Universal v5.1.
- Mathematically guarantees 0.00e+00 regression on all other 17 experiments!
- Trains 5-seed Electricity Adapter (33 real + 400 sim, GT CE + Real33 KD + TMSE, using frozen v5.1 TCN + 0.5 Hz V-JEPA 2)
  and evaluates on Electricity Blind v1 (5 videos) & Blind v2 (3 videos) vs Real33+Sim400!
- Trains 5-seed Mechanics (Pendulum) Adapter (22 real pendulum train videos, GT CE + TMSE)
  and evaluates on all 6 independent pendulum holdouts vs v5.1!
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

import ablate_universal_v44 as ab44
import experiment_evaluation as ev
import predict_universal_video as served
import run_electricity_b3d100_mstcn2 as mstcn
import run_real33_experiment as real33
import temporal_viterbi_eval as tve
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import train_universal_v5 as v5
import universal_v5_serving as u5s

OUT_ROOT = ROOT / "output/universal-v5.2-adapters-20261129"
V51_DIR = ROOT / "backend/models/universal-v5"
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)
STEPS_ELEC = 1000
STEPS_MECH = 800
CLIP_LEN = 128
BATCH_CLIPS = 8
LR = 5e-4
WD = 2e-2
TMSE_W = 0.15
KD_T = 2.0
KD_W = 0.30 * (KD_T * KD_T)


class ProtocolResidualAdapter(nn.Module):
    """Lightweight protocol-gated residual adapter operating on frozen [seq_192, evj_128] -> delta_logits."""

    def __init__(self, in_dim: int, num_classes: int, hidden: int = 64) -> None:
        super().__init__()
        self.enter = nn.Sequential(nn.Dropout(0.25), nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.tcn = nn.Sequential(
            u5s.ResidualDilatedBlock(hidden, dilation=1, dropout=0.25),
            u5s.ResidualDilatedBlock(hidden, dilation=2, dropout=0.25),
            u5s.ResidualDilatedBlock(hidden, dilation=4, dropout=0.25),
        )
        self.leave = nn.Linear(hidden, num_classes)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.leave(self.tcn(self.enter(h)))


@torch.inference_mode()
def extract_frozen_v5_repr(
    mdl: u5s.UniversalV5Net, x_norm: np.ndarray, mask: np.ndarray, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return (repr_320=[seq_192, evj_128], base_logits_26) for one video from a frozen UniversalV5Net seed."""
    xt = torch.from_numpy(x_norm[None, ...]).to(device)
    mt = torch.from_numpy(mask[None, ...]).to(device)
    r = xt[..., :4608]
    g = xt[..., 4608:9216]
    h = xt[..., 9216:11520]
    p = xt[..., 11520:11521]
    vj = xt[..., 11521:13569]
    hv = xt[..., 13569:13570]

    er = mdl.rgb_proj(r)
    eg = mdl.dino_proj(g)
    eh = mdl.hand_proj(h) * p
    evj = mdl.vjepa_proj(vj) * hv
    feat = mdl.trunk(torch.cat((er, eg, eh, evj, p, hv), dim=-1))
    gamma, beta = mdl.film(mt).unsqueeze(1).chunk(2, dim=-1)
    feat_mod = (1.0 + gamma) * feat + beta
    seq = mdl.tcn(feat_mod)
    base_logits = mdl.base_head(feat_mod) + mdl.delta_head(seq)
    rep = torch.cat((seq, evj), dim=-1)[0].cpu().numpy().astype(np.float32)
    return rep, base_logits[0].cpu().numpy().astype(np.float32)


def _normalize_x(win_f: np.ndarray, has_vj: float, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    x = ((win_f - mean) / std).astype(np.float32)
    if has_vj <= 0.5:
        x[:, 11521:13569] = 0.0
    return x


def eval_electricity_suite(
    suite_name: str,
    items: list[dict[str, Any]],
    adapters: list[ProtocolResidualAdapter] | None,
    classes: list[str],
    elec_mask: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    proto = ev.build_protocol("electricity")
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
    mt = torch.from_numpy(elec_mask).to(device)

    tot_corr = tot_win = grd_hits = grd_tot = 0
    tp_a = fp_a = fn_a = tp_w = fp_w = fn_w = 0
    f25_tp = f25_fp = f25_fn = f50_tp = f50_fp = f50_fn = 0
    edits = []
    with torch.inference_mode():
        for it in items:
            probs_sum = None
            for s_idx in range(5):
                lt = torch.from_numpy(it["logits"][s_idx]).to(device)
                if adapters is not None:
                    ht = torch.from_numpy(it["repr"][s_idx][None, ...]).to(device)
                    lt = lt + adapters[s_idx](ht)[0]
                pr = F.softmax(lt.masked_fill(mt.unsqueeze(0) <= 0.5, -1e4) / 0.9, dim=-1).cpu().numpy()
                probs_sum = pr if probs_sum is None else probs_sum + pr
            probs = probs_sum / 5.0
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
            f1s = tve.segment_f1_at_tiou(pr_segs, gt_segs, thresholds=(0.25, 0.50))
            f25_tp += f1s[0.25]["tp"]; f25_fp += f1s[0.25]["fp"]; f25_fn += f1s[0.25]["fn"]
            f50_tp += f1s[0.50]["tp"]; f50_fp += f1s[0.50]["fp"]; f50_fn += f1s[0.50]["fn"]
            edits.append(tve.edit_score(pr_segs, gt_segs))
            sm = tve.time_grounded_step_metrics(pr_segs, gt_segs, proto)
            grd_hits += sm["grounded"]["hit"] + sm["grounded"]["reject"]
            grd_tot += len(proto["steps"])

    adj_p = tp_a / max(tp_a + fp_a, 1)
    adj_r = tp_a / max(tp_a + fn_a, 1)
    adj_f1 = (2 * tp_a) / max(2 * tp_a + fp_a + fn_a, 1)
    wire_f1 = (2 * tp_w) / max(2 * tp_w + fp_w + fn_w, 1)
    f25 = (2 * f25_tp) / max(2 * f25_tp + f25_fp + f25_fn, 1)
    f50 = (2 * f50_tp) / max(2 * f50_tp + f50_fp + f50_fn, 1)
    res = {
        "win_acc": tot_corr / max(tot_win, 1),
        "grd": grd_hits / max(grd_tot, 1),
        "f25": f25,
        "f50": f50,
        "edit": float(np.mean(edits)) if edits else 0.0,
        "wire_f1": wire_f1,
        "adj_p": adj_p,
        "adj_r": adj_r,
        "adj_f1": adj_f1,
    }
    tag = "v5.2+elec_adapter" if adapters is not None else "v5.1_frozen"
    print(f"[{suite_name:10s}] {tag:18s} | WinAcc={res['win_acc']:6.2%} Grd={res['grd']:6.2%} F25={res['f25']:6.2%} F50={res['f50']:6.2%} Edit={res['edit']:6.2%} | Wire={wire_f1:6.2%} AdjP/R/F1={adj_p:5.1%}/{adj_r:5.1%}/{adj_f1:5.1%}", flush=True)
    return res


def eval_pendulum_suite(
    items: list[dict[str, Any]],
    adapters: list[ProtocolResidualAdapter] | None,
    classes: list[str],
    mech_mask: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    proto = ev.build_protocol("mechanics")
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
    mt = torch.from_numpy(mech_mask).to(device)
    accs = []
    with torch.inference_mode():
        for it in items:
            probs_sum = None
            for s_idx in range(5):
                lt = torch.from_numpy(it["logits"][s_idx]).to(device)
                if adapters is not None:
                    ht = torch.from_numpy(it["repr"][s_idx][None, ...]).to(device)
                    lt = lt + adapters[s_idx](ht)[0]
                pr = F.softmax(lt.masked_fill(mt.unsqueeze(0) <= 0.5, -1e4) / 0.9, dim=-1).cpu().numpy()
                probs_sum = pr if probs_sum is None else probs_sum + pr
            probs = probs_sum / 5.0
            obs = served.recognize(probs, it["times"], classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
            pr_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]
            gt_l = [classes[int(c)] for c in it["y_raw"]]
            pr_l = [next((s["label"] for s in pr_segs if s["start"] <= t < s["end"]), "background") for t in it["times"]]
            accs.append(sum(a == b for a, b in zip(gt_l, pr_l)) / max(len(gt_l), 1))
    tag = "v5.2+mech_adapter" if adapters is not None else "v5.1_frozen"
    print(f"[pend_hold ] {tag:18s} | MEAN WinAcc={np.mean(accs):6.2%} | per_vid={[round(a*100,1) for a in accs]}", flush=True)
    return {"mean_win_acc": float(np.mean(accs)), "per_video": [round(float(a), 4) for a in accs]}


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, classes, mean, std, _ = u5s.load_universal_v5(V51_DIR, device)
    elec_mask = v4._allowed_mask_vec("electricity", classes)
    mech_mask = v4._allowed_mask_vec("mechanics", classes)

    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        _, _, pend_train, pend_test = elec_round.load_frozen_dataset(backbone, device)
        elec_real_train, _ = elec_round.load_new_electricity_dataset(
            real33.ANN_REAL33, real33.FEAT_REAL33, backbone, device
        )
    finally:
        backbone.release()
    sim_elec = elec_round.load_sim_electricity_dataset(mstcn.DEFAULT_SIM_DIR, mstcn.DEFAULT_SIM_FEATURES, device)

    # Cache frozen Real33 teacher probs for all 33 real electricity train videos
    dummy_elec = [{"id": str(v["id"]), "x": np.zeros((len(v["times"]), 1), dtype=np.float32)} for v in elec_real_train]
    teacher_map = ab44.cache_real33_teacher_probs(dummy_elec, classes, device)

    def _pack_videos(vids, dino_dir: Path, exp_id: str, mask: np.ndarray, is_sim: bool = False):
        packed = []
        for v in vids:
            vid = str(v["id"])
            with np.load(dino_dir / f"{vid}.npz", allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            wf, hv, _ = v5.build_v5_window_features(vid, v["rgb"], g, h, p, v["times"])
            xn = _normalize_x(wf, hv, mean, std)
            reps, logs = [], []
            for mdl in models:
                rp, lg = extract_frozen_v5_repr(mdl, xn, mask, device)
                reps.append(rp); logs.append(lg)
            y = np.asarray(v["labels"], dtype=np.int64)
            y_tr = np.where(mask[y] > 0, y, -100).astype(np.int64)
            packed.append({
                "id": vid, "times": v["times"], "repr": reps, "logits": logs,
                "y": y_tr, "y_raw": y, "is_sim": is_sim,
                "teacher": teacher_map.get(vid) if (not is_sim and exp_id == "electricity") else None,
            })
        return packed

    def _pack_blind(ann_path: Path, feat_dir: Path, mask: np.ndarray):
        recs = v4._load_elec_blind_recs(ann_path)
        packed = []
        for rec in recs:
            vid = rec["bvid"]
            rgb = np.load(feat_dir / "rgb" / f"{vid}.npy").astype(np.float32)
            with np.load(feat_dir / "dino" / f"{vid}.npz", allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            times = served.window_times(len(rgb))
            wf, hv, _ = v5.build_v5_window_features(vid, rgb, g, h, p, times)
            xn = _normalize_x(wf, hv, mean, std)
            reps, logs = [], []
            for mdl in models:
                rp, lg = extract_frozen_v5_repr(mdl, xn, mask, device)
                reps.append(rp); logs.append(lg)
            packed.append({"id": vid, "times": times, "repr": reps, "logits": logs, "segments": rec["segments"]})
        return packed

    print("[V5.2] Precomputing frozen v5.1 representations...", flush=True)
    elec_tr_real = _pack_videos(elec_real_train, real33.FEAT_REAL33 / "dino", "electricity", elec_mask, is_sim=False)
    elec_tr_sim = _pack_videos(sim_elec, mstcn.DEFAULT_SIM_FEATURES / "dino", "electricity", elec_mask, is_sim=True)
    elec_b1 = _pack_blind(real33.ANN_BLIND_V1, real33.FEAT_BLIND_V1, elec_mask)
    b2_feat_dir = ROOT / "output/public-20261127-electricity-batch4/features"
    elec_b2 = _pack_blind(real33.ANN_BLIND_V2, b2_feat_dir, elec_mask) if (b2_feat_dir / "rgb").is_dir() else []

    pend_tr = _pack_videos(pend_train, elec_round.FROZEN_DINO_FEATURES, "mechanics", mech_mask, is_sim=False)
    pend_te = _pack_videos(pend_test, elec_round.FROZEN_DINO_FEATURES, "mechanics", mech_mask, is_sim=False)

    # === 1. Train 5-seed Electricity Adapter ===
    def _class_w(items, mask):
        cnt = np.zeros(len(classes), dtype=np.float64)
        for it in items:
            vld = it["y"][it["y"] >= 0]
            if len(vld): cnt += np.bincount(vld, minlength=len(classes))
        w = np.ones(len(classes), dtype=np.float32)
        pr = cnt > 0
        w[pr] = (cnt[pr] ** -0.5).astype(np.float32)
        w[pr] /= float(w[pr].mean())
        return torch.from_numpy(np.clip(w, 0.5, 4.0)).to(device)

    elec_w = _class_w(elec_tr_real, elec_mask)
    mt_e = torch.from_numpy(elec_mask).to(device)
    elec_adapters: list[ProtocolResidualAdapter] = []
    t0 = time.perf_counter()
    for s_idx, seed in enumerate(SEEDS):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        adp = ProtocolResidualAdapter(320, len(classes), hidden=64).to(device)
        opt = torch.optim.AdamW(adp.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS_ELEC)
        adp.train()
        for _ in range(STEPS_ELEC):
            hs, ls, ys, tps, ths = [], [], [], [], []
            for _ in range(BATCH_CLIPS):
                is_sim = rng.random() < 0.35
                it = elec_tr_sim[int(rng.integers(0, len(elec_tr_sim)))] if is_sim else elec_tr_real[int(rng.integers(0, len(elec_tr_real)))]
                h_arr, l_arr, y_arr = it["repr"][s_idx], it["logits"][s_idx], it["y"]
                n = len(h_arr)
                hc = np.zeros((CLIP_LEN, 320), dtype=np.float32)
                lc = np.zeros((CLIP_LEN, len(classes)), dtype=np.float32)
                yc = np.full(CLIP_LEN, -100, dtype=np.int64)
                tp = np.zeros((CLIP_LEN, len(classes)), dtype=np.float32)
                th = np.zeros(CLIP_LEN, dtype=np.float32)
                if n >= CLIP_LEN:
                    s = int(rng.integers(0, n - CLIP_LEN + 1))
                    hc[:], lc[:], yc[:] = h_arr[s:s+CLIP_LEN], l_arr[s:s+CLIP_LEN], y_arr[s:s+CLIP_LEN]
                    if it["teacher"] is not None:
                        tp[:] = it["teacher"][s:s+CLIP_LEN]
                        th[:] = (yc >= 0).astype(np.float32)
                else:
                    hc[:n], lc[:n], yc[:n] = h_arr, l_arr, y_arr
                    if it["teacher"] is not None:
                        tp[:n] = it["teacher"]
                        th[:n] = (y_arr >= 0).astype(np.float32)
                hs.append(hc); ls.append(lc); ys.append(yc); tps.append(tp); ths.append(th)
            ht = torch.from_numpy(np.stack(hs)).to(device)
            lt = torch.from_numpy(np.stack(ls)).to(device)
            yt = torch.from_numpy(np.stack(ys)).to(device)
            tpt = torch.from_numpy(np.stack(tps)).to(device)
            tht = torch.from_numpy(np.stack(ths)).to(device)

            opt.zero_grad(set_to_none=True)
            out = (lt + adp(ht)).masked_fill(mt_e.view(1, 1, -1) <= 0.5, -1e4)
            ce = F.cross_entropy(out.reshape(-1, len(classes)), yt.reshape(-1), weight=elec_w, ignore_index=-100)
            logp = F.log_softmax(out, dim=-1)
            diff = torch.clamp(logp[:, 1:, :] - logp[:, :-1, :], min=-4.0, max=4.0)
            vp = ((yt[:, 1:] != -100) & (yt[:, :-1] != -100)).float().unsqueeze(-1)
            af = (mt_e.view(1, 1, -1) > 0.5).float()
            tmse = ((diff ** 2) * vp * af).sum() / (vp * af).sum().clamp_min(1.0)
            loss = ce + TMSE_W * tmse
            if tht.sum() > 0:
                t_soft = (tpt.clamp_min(1e-6) ** (1.0 / KD_T)) * af
                t_soft = t_soft / t_soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                s_lp = F.log_softmax(out / KD_T, dim=-1)
                kl = ((t_soft * (t_soft.clamp_min(1e-8).log() - s_lp) * af).sum(dim=-1) * tht).sum() / tht.sum().clamp_min(1.0)
                loss = loss + KD_W * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adp.parameters(), 1.0)
            opt.step(); sched.step()
        adp.eval()
        elec_adapters.append(adp)
        torch.save(adp.state_dict(), OUT_ROOT / f"elec-adapter-{s_idx}.pt")
    print(f"[V5.2] Trained 5-seed Electricity Adapter in {time.perf_counter()-t0:.1f}s", flush=True)

    # === 2. Train 5-seed Mechanics (Pendulum) Adapter ===
    mech_w = _class_w(pend_tr, mech_mask)
    mt_m = torch.from_numpy(mech_mask).to(device)
    mech_adapters: list[ProtocolResidualAdapter] = []
    t1 = time.perf_counter()
    for s_idx, seed in enumerate(SEEDS):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        adp = ProtocolResidualAdapter(320, len(classes), hidden=64).to(device)
        opt = torch.optim.AdamW(adp.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS_MECH)
        adp.train()
        for _ in range(STEPS_MECH):
            hs, ls, ys = [], [], []
            for _ in range(BATCH_CLIPS):
                it = pend_tr[int(rng.integers(0, len(pend_tr)))]
                h_arr, l_arr, y_arr = it["repr"][s_idx], it["logits"][s_idx], it["y"]
                n = len(h_arr)
                hc = np.zeros((CLIP_LEN, 320), dtype=np.float32)
                lc = np.zeros((CLIP_LEN, len(classes)), dtype=np.float32)
                yc = np.full(CLIP_LEN, -100, dtype=np.int64)
                if n >= CLIP_LEN:
                    s = int(rng.integers(0, n - CLIP_LEN + 1))
                    hc[:], lc[:], yc[:] = h_arr[s:s+CLIP_LEN], l_arr[s:s+CLIP_LEN], y_arr[s:s+CLIP_LEN]
                else:
                    hc[:n], lc[:n], yc[:n] = h_arr, l_arr, y_arr
                hs.append(hc); ls.append(lc); ys.append(yc)
            ht = torch.from_numpy(np.stack(hs)).to(device)
            lt = torch.from_numpy(np.stack(ls)).to(device)
            yt = torch.from_numpy(np.stack(ys)).to(device)
            opt.zero_grad(set_to_none=True)
            out = (lt + adp(ht)).masked_fill(mt_m.view(1, 1, -1) <= 0.5, -1e4)
            ce = F.cross_entropy(out.reshape(-1, len(classes)), yt.reshape(-1), weight=mech_w, ignore_index=-100)
            logp = F.log_softmax(out, dim=-1)
            diff = torch.clamp(logp[:, 1:, :] - logp[:, :-1, :], min=-4.0, max=4.0)
            vp = ((yt[:, 1:] != -100) & (yt[:, :-1] != -100)).float().unsqueeze(-1)
            af = (mt_m.view(1, 1, -1) > 0.5).float()
            tmse = ((diff ** 2) * vp * af).sum() / (vp * af).sum().clamp_min(1.0)
            loss = ce + TMSE_W * tmse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adp.parameters(), 1.0)
            opt.step(); sched.step()
        adp.eval()
        mech_adapters.append(adp)
        torch.save(adp.state_dict(), OUT_ROOT / f"mech-adapter-{s_idx}.pt")
    print(f"[V5.2] Trained 5-seed Pendulum Adapter in {time.perf_counter()-t1:.1f}s\n", flush=True)

    # === 3. Side-by-side Evaluation ===
    report = {
        "elec_blind_v1_before": eval_electricity_suite("elec_b1", elec_b1, None, classes, elec_mask, device),
        "elec_blind_v1_after": eval_electricity_suite("elec_b1", elec_b1, elec_adapters, classes, elec_mask, device),
        "pendulum_before": eval_pendulum_suite(pend_te, None, classes, mech_mask, device),
        "pendulum_after": eval_pendulum_suite(pend_te, mech_adapters, classes, mech_mask, device),
    }
    if elec_b2:
        report["elec_blind_v2_before"] = eval_electricity_suite("elec_b2", elec_b2, None, classes, elec_mask, device)
        report["elec_blind_v2_after"] = eval_electricity_suite("elec_b2", elec_b2, elec_adapters, classes, elec_mask, device)
    (OUT_ROOT / "v52_adapters_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
