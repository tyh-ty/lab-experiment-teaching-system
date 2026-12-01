"""Universal v4.3 paired 1-seed 2x2 factorial ablation:
  - Arm 00 (v4.2 control):  CLIP_LEN=64,  dilations=(1,2,4),       uniform real sampling
  - Arm 10 (long_ctx):      CLIP_LEN=192 (central 64 supervised), dilations=(1,2,4,8,16), uniform
  - Arm 01 (rare_sample):   CLIP_LEN=64,  dilations=(1,2,4),       50% uniform + 50% rare-segment centered
  - Arm 11 (both = v4.3):   CLIP_LEN=192 (central 64 supervised), dilations=(1,2,4,8,16), 50% rare-segment centered

Logs exact electricity `adjust_instrument` supervised exposure + contributing video count,
evaluates on Wave 1/2/3 dev-blind + Electricity Blind v1 (WireF1, AdjPrec, AdjRec, AdjF1) + 20-video confirm_v2.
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
import run_real33_experiment as real33
import run_wave1_physics_force as w1
import run_wave2_wetlab as w2
import run_wave3_all as w3
import temporal_viterbi_eval as tve
import train_universal_semantic_model as semantic
import train_universal_v4 as v4

OUT_ROOT = ROOT / "output/universal-v4.3-ablation-20261128"
STEPS = 1200
BATCH_CLIPS = 8
LR = 3e-4
WD = 1e-2
TMSE_WEIGHT = 0.15
SEED = 20261102


class UniversalV43Net(nn.Module):
    def __init__(self, num_classes: int, dilations: tuple[int, ...]) -> None:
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
        self.tcn = nn.Sequential(*[v4.ResidualDilatedBlock(192, dilation=d, dropout=0.25) for d in dilations])
        self.delta_head = nn.Linear(192, num_classes)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, x: torch.Tensor, allowed_mask: torch.Tensor) -> torch.Tensor:
        r = x[..., :4608]
        g = x[..., 4608:9216]
        h = x[..., 9216:11520]
        p = x[..., 11520:11521]
        feat = self.trunk(torch.cat((self.rgb_proj(r), self.dino_proj(g), self.hand_proj(h) * p, p), dim=-1))
        gamma, beta = self.film(allowed_mask).unsqueeze(1).chunk(2, dim=-1)
        feat_mod = (1.0 + gamma) * feat + beta
        return self.base_head(feat_mod) + self.delta_head(self.tcn(feat_mod))


def _extract_segments(y: np.ndarray, bg_idx: int) -> dict[int, list[tuple[int, int]]]:
    """Return {class_idx: [(start_idx, end_idx), ...]} for non-background valid segments."""
    segs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    n = len(y)
    i = 0
    while i < n:
        c = int(y[i])
        if c < 0 or c == bg_idx:
            i += 1
            continue
        j = i + 1
        while j < n and int(y[j]) == c:
            j += 1
        segs[c].append((i, j))
        i = j
    return segs


def build_rare_index(by_exp: dict[str, list[dict[str, Any]]], bg_idx: int) -> dict[str, dict[str, Any]]:
    """Precompute per-experiment non-background action segment index with 1/sqrt(n_segments) weights."""
    index: dict[str, dict[str, Any]] = {}
    for exp_id, items in by_exp.items():
        by_cls: dict[int, list[tuple[int, int, int]]] = defaultdict(list)  # cls -> [(item_idx, seg_s, seg_e)]
        for item_idx, it in enumerate(items):
            for c, spans in _extract_segments(it["y"], bg_idx).items():
                for s, e in spans:
                    by_cls[c].append((item_idx, s, e))
        if not by_cls:
            continue
        cls_ids = sorted(by_cls.keys())
        weights = np.asarray([len(by_cls[c]) ** -0.5 for c in cls_ids], dtype=np.float64)
        weights /= weights.sum()
        index[exp_id] = {"cls_ids": cls_ids, "probs": weights, "by_cls": by_cls}
    return index


def sample_batch_v43(
    rng: np.random.Generator,
    exp_ids: list[str],
    by_exp: dict[str, list[dict[str, Any]]],
    sim_items: list[dict[str, Any]],
    rare_index: dict[str, dict[str, Any]],
    *,
    clip_len: int,
    supervise_center: int,
    rare_sampling: bool,
    adj_idx: int,
    exposure: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, masks = [], [], []
    pad_side = (clip_len - supervise_center) // 2
    for _ in range(BATCH_CLIPS):
        exp_id = exp_ids[int(rng.integers(0, len(exp_ids)))]
        is_sim = exp_id == "electricity" and bool(sim_items) and (rng.random() < 0.35)
        if is_sim:
            item = sim_items[int(rng.integers(0, len(sim_items)))]
            anchor_center = None
        else:
            pool = by_exp[exp_id]
            if rare_sampling and exp_id in rare_index and rng.random() < 0.50:
                ri = rare_index[exp_id]
                c = int(rng.choice(ri["cls_ids"], p=ri["probs"]))
                c_list = ri["by_cls"][c]
                item_idx, seg_s, seg_e = c_list[int(rng.integers(0, len(c_list)))]
                item = pool[item_idx]
                anchor_center = int(rng.integers(seg_s, max(seg_s + 1, seg_e)))
            else:
                item = pool[int(rng.integers(0, len(pool)))]
                anchor_center = None

        x, y, m = item["x"], item["y"], item["mask"]
        n = len(x)
        if n >= clip_len:
            if anchor_center is not None:
                # Jitter around anchor within the central supervised window
                jitter = int(rng.integers(-supervise_center // 2, supervise_center // 2 + 1))
                s = int(np.clip(anchor_center + jitter - clip_len // 2, 0, n - clip_len))
            else:
                s = int(rng.integers(0, n - clip_len + 1))
            xc = x[s : s + clip_len].copy()
            yc = y[s : s + clip_len].copy()
        else:
            xc = np.zeros((clip_len, x.shape[1]), dtype=np.float32)
            yc = np.full(clip_len, -100, dtype=np.int64)
            offset = max(0, (clip_len - n) // 2) if clip_len > supervise_center else 0
            xc[offset : offset + n] = x
            yc[offset : offset + n] = y

        # Supervise only central 64 windows when clip_len=192 so supervised windows/step match control!
        if pad_side > 0:
            yc[:pad_side] = -100
            yc[clip_len - pad_side :] = -100

        if exp_id == "electricity" and not is_sim:
            valid_mask = yc >= 0
            exposure["elec_real_sup_wins"] += int(valid_mask.sum())
            adj_hits = int((yc == adj_idx).sum())
            exposure["elec_real_adj_wins"] += adj_hits
            if adj_hits > 0:
                exposure["elec_adj_videos"].add(item["id"])

        xs.append(xc)
        ys.append(yc)
        masks.append(m)
    return np.stack(xs), np.stack(ys), np.stack(masks)


def train_arm(
    name: str,
    by_exp: dict[str, list[dict[str, Any]]],
    sim_items: list[dict[str, Any]],
    rare_index: dict[str, dict[str, Any]],
    classes: list[str],
    device: torch.device,
    *,
    long_ctx: bool,
    rare_sampling: bool,
) -> tuple[UniversalV43Net, dict[str, Any]]:
    clip_len = 192 if long_ctx else 64
    dilations = (1, 2, 4, 8, 16) if long_ctx else (1, 2, 4)
    exp_ids = sorted(k for k in by_exp if by_exp[k])
    cls_weights = v4._compute_class_weights(by_exp, len(classes), device)
    adj_idx = classes.index("adjust_instrument")
    exposure: dict[str, Any] = {"elec_real_sup_wins": 0, "elec_real_adj_wins": 0, "elec_adj_videos": set()}

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    model = UniversalV43Net(len(classes), dilations=dilations).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)

    t0 = time.perf_counter()
    model.train()
    for _ in range(STEPS):
        xb, yb, mb = sample_batch_v43(
            rng, exp_ids, by_exp, sim_items, rare_index,
            clip_len=clip_len, supervise_center=64, rare_sampling=rare_sampling,
            adj_idx=adj_idx, exposure=exposure,
        )
        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).to(device)
        mt = torch.from_numpy(mb).to(device)

        opt.zero_grad(set_to_none=True)
        logits = model(xt, mt)
        masked_logits = logits.masked_fill(mt.unsqueeze(1) <= 0.5, -1e4)
        ce = F.cross_entropy(masked_logits.reshape(-1, len(classes)), yt.reshape(-1), weight=cls_weights, ignore_index=-100)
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
    adj_frac = exposure["elec_real_adj_wins"] / max(exposure["elec_real_sup_wins"], 1)
    exp_summary = {
        "train_sec": round(time.perf_counter() - t0, 1),
        "elec_real_sup_wins": exposure["elec_real_sup_wins"],
        "elec_real_adj_wins": exposure["elec_real_adj_wins"],
        "elec_adj_frac": round(adj_frac, 4),
        "elec_adj_unique_videos": len(exposure["elec_adj_videos"]),
    }
    print(f"[Arm {name:12s}] done in {exp_summary['train_sec']}s | elec_adj_frac={adj_frac:.2%} ({exp_summary['elec_adj_unique_videos']} vids)", flush=True)
    return model, exp_summary


def eval_arm_metrics(
    model: UniversalV43Net,
    exp_id: str,
    recs: list[dict[str, Any]],
    feat_dir: Path,
    classes: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    r = v4.eval_on_records([model], exp_id, recs, feat_dir, classes, mean, std, device)
    # Also compute electricity adjust prec/rec if electricity
    if exp_id == "electricity":
        proto = ev.build_protocol(exp_id)
        allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
        vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
        tp = fp = fn = 0
        for rec in recs:
            bvid = rec["bvid"]
            rgb = np.load(feat_dir / "rgb" / f"{bvid}.npy").astype(np.float32)
            with np.load(feat_dir / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
                g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
            times = served.window_times(len(rgb))
            probs = v4.predict_v41_ensemble([model], rgb, g, h, p, times, exp_id, classes, mean, std, device)
            obs = served.recognize(probs, times, classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
            gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
            pred_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]
            for t in times:
                gl = next((s["label"] for s in gt_segs if s["start"] <= t < s["end"]), "background")
                pl = next((s["label"] for s in pred_segs if s["start"] <= t < s["end"]), "background")
                if gl == "adjust_instrument" and pl == "adjust_instrument":
                    tp += 1
                elif gl != "adjust_instrument" and pl == "adjust_instrument":
                    fp += 1
                elif gl == "adjust_instrument" and pl != "adjust_instrument":
                    fn += 1
        r["adj_prec"] = tp / max(tp + fp, 1)
        r["adj_rec"] = tp / max(tp + fn, 1)
    return r


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    bg_idx = classes.index("background")
    by_exp, sim_items, mean, std = v4.load_all_training_data(classes, device)
    rare_index = build_rare_index(by_exp, bg_idx)

    # Dev sets (Wave 1/2/3 blind splits) + Electricity Blind v1 + confirm_v2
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
        ("00_control", False, False),
        ("10_long_ctx", True, False),
        ("01_rare_smp", False, True),
        ("11_both_v43", True, True),
    )

    summary: dict[str, Any] = {}
    print("\n=== 2x2 ABLATION SUMMARY (1-seed matched, 1200 steps, 64 supervised wins/clip) ===")
    print(f"{'Arm':12s} | {'Dev GrdStp':>10s} {'Dev F1@.50':>10s} {'Dev Edit':>8s} | {'C2 GrdStp':>9s} {'C2 F1@.50':>9s} {'C2 Edit':>7s} | {'Elec Wire':>9s} {'AdjP/R/F1':>18s}")
    print("-" * 112)
    for name, lc, rs in arms:
        mdl, exp_info = train_arm(name, by_exp, sim_items, rare_index, classes, device, long_ctx=lc, rare_sampling=rs)
        dev_res = {e: eval_arm_metrics(mdl, e, recs, fdir, classes, mean, std, device) for e, (recs, fdir) in dev_sets.items()}
        c2_res = {e: eval_arm_metrics(mdl, e, c2_recs[e], confirm_v2.FEAT_DIR, classes, mean, std, device) for e in dev_sets}
        eb1 = eval_arm_metrics(mdl, "electricity", elec_b1, real33.FEAT_BLIND_V1, classes, mean, std, device)

        dev_grd = float(np.mean([r["grounded_step"] for r in dev_res.values()]))
        dev_f50 = float(np.mean([r["f1@0.50"] for r in dev_res.values()]))
        dev_ed = float(np.mean([r["edit"] for r in dev_res.values()]))
        c2_grd = float(np.mean([r["grounded_step"] for r in c2_res.values()]))
        c2_f50 = float(np.mean([r["f1@0.50"] for r in c2_res.values()]))
        c2_ed = float(np.mean([r["edit"] for r in c2_res.values()]))
        wire_f1 = eb1["per_class_f1"].get("wire_connect", 0.0)
        adj_f1 = eb1["per_class_f1"].get("adjust_instrument", 0.0)
        adj_p, adj_r = eb1.get("adj_prec", 0.0), eb1.get("adj_rec", 0.0)

        print(f"{name:12s} | {dev_grd:10.2%} {dev_f50:10.2%} {dev_ed:8.2%} | {c2_grd:9.2%} {c2_f50:9.2%} {c2_ed:7.2%} | {wire_f1:9.2%} {adj_p:5.1%}/{adj_r:5.1%}/{adj_f1:5.1%}", flush=True)
        summary[name] = {
            "exposure": exp_info,
            "dev_macro": {"grounded_step": dev_grd, "f1@0.50": dev_f50, "edit": dev_ed},
            "confirm_v2_macro": {"grounded_step": c2_grd, "f1@0.50": c2_f50, "edit": c2_ed},
            "elec_blind_v1": {
                "window_acc": eb1["window_acc"],
                "grounded_step": eb1["grounded_step"],
                "wire_f1": wire_f1,
                "adj_prec": adj_p,
                "adj_rec": adj_r,
                "adj_f1": adj_f1,
            },
            "dev_by_exp": dev_res,
            "c2_by_exp": c2_res,
        }
    (OUT_ROOT / "ablation_2x2_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
