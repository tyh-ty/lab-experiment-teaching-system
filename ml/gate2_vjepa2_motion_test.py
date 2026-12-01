"""Gate 2 (Codex V-JEPA 2 motion proof):
1. Extract 0.5 Hz (step=10 at 5 FPS) V-JEPA 2 (weights/vjepa2-vitl-ssv2) features for 33 real electricity train
   videos + 5 Electricity Blind v1 videos — BOTH chronological clips AND within-clip shuffled-frame control clips
   in a single video decode pass (resumable per video).
2. Freeze Universal v4.3 (seed 0) and fit a small zero-init linear residual head (2048 -> 26) on:
   - Arm 0: Frozen v4.3 alone
   - Arm 1: Frozen v4.3 + shuffled-clip V-JEPA 2 control
   - Arm 2: Frozen v4.3 + chronological-clip V-JEPA 2
3. Report Electricity Blind v1 WinAcc, GrdStp, F1@0.50, WireF1, AdjPrec, AdjRec, AdjF1.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import VJEPA2ForVideoClassification

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import experiment_evaluation as ev
import extract_vjepa2_features as vj
import predict_universal_video as served
import run_real33_experiment as real33
import temporal_viterbi_eval as tve
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic
import train_universal_v4 as v4
import universal_v4_serving as u4s

OUT_ROOT = ROOT / "output/gate2-vjepa2-elec-20261129"
FEAT_DIR = OUT_ROOT / "features"
CLIP_STEP = 10  # 0.5 Hz at 5 FPS
SEED = 20261102


def _resize_center_crop_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    scale = vj.SIZE / min(h, w)
    resized = cv2.resize(frame_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    top, left = (resized.shape[0] - vj.SIZE) // 2, (resized.shape[1] - vj.SIZE) // 2
    return resized[top : top + vj.SIZE, left : left + vj.SIZE, ::-1].copy()


@torch.inference_mode()
def _encode_clips(model, frames: np.ndarray, ends: np.ndarray, device: torch.device, *, shuffle: bool, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, len(ends), vj.BATCH):
        batch_ends = ends[start : start + vj.BATCH]
        clip_list = []
        for end in batch_ends:
            idxs = vj.clip_indices(int(end))
            if shuffle:
                idxs = rng.permutation(idxs)
            clip_list.append(frames[idxs])
        clips = np.stack(clip_list).transpose(0, 1, 4, 2, 3).astype(np.float32) / 255.0
        tensor = torch.from_numpy((clips - vj.MEAN) / vj.STD).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            tokens = model.vjepa2(pixel_values_videos=tensor, skip_predictor=True).last_hidden_state
            pooled = model.pooler(tokens)
        out.append(torch.cat([tokens.mean(1), pooled], dim=1).float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def _find_video_path(vid: str, root_hint: Path | None = None, rel_hint: str | None = None) -> Path | None:
    if root_hint is not None and rel_hint is not None:
        p = root_hint / rel_hint
        if p.is_file():
            return p
        if p.is_dir() and (p / "video.mp4").is_file():
            return p / "video.mp4"
    for ext in (".mp4", ".mkv", ".mov", ".webm"):
        matches = list((ROOT / "datasets").rglob(f"{vid}{ext}"))
        if matches:
            return matches[0]
    dir_matches = list((ROOT / "datasets").rglob(f"{vid}/video.mp4"))
    if dir_matches:
        return dir_matches[0]
    return None


def extract_vjepa2_for_videos(video_specs: list[tuple[str, Path]], device: torch.device) -> None:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(vid, vp) for vid, vp in video_specs if not (FEAT_DIR / f"{vid}.npz").is_file()]
    if not todo:
        print(f"[Gate2 Feat] All {len(video_specs)} V-JEPA2 feature files already cached", flush=True)
        return
    model = VJEPA2ForVideoClassification.from_pretrained(vj.WEIGHTS, local_files_only=True).eval().to(device)
    for idx, (vid, vp) in enumerate(todo, 1):
        t0 = time.perf_counter()
        rgb_frames = [_resize_center_crop_rgb(f) for f in served.iter_timestamped_rgb_frames(vp)]
        arr = np.stack(rgb_frames, axis=0)
        ends = vj.clip_ends(len(arr), step=CLIP_STEP)
        f_chrono = _encode_clips(model, arr, ends, device, shuffle=False, seed=SEED + idx)
        f_shuf = _encode_clips(model, arr, ends, device, shuffle=True, seed=SEED + 1000 + idx)
        np.savez_compressed(
            FEAT_DIR / f"{vid}.npz",
            ends=ends.astype(np.int32),
            n_frames=np.int32(len(arr)),
            chrono=f_chrono,
            shuffled=f_shuf,
        )
        print(f"[Gate2 Feat {idx:02d}/{len(todo)}] {vid} frames={len(arr)} clips={len(ends)} in {time.perf_counter()-t0:.1f}s", flush=True)
    del model
    torch.cuda.empty_cache()


def align_clips_to_times(ends: np.ndarray, feats: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Nearest causal (<= t) or nearest clip alignment from 0.5 Hz V-JEPA2 clips to window times."""
    clip_times = ends.astype(np.float32) / 5.0
    idx = np.clip(np.searchsorted(clip_times, times, side="right") - 1, 0, len(feats) - 1)
    return feats[idx].astype(np.float32)


class ZeroInitLinearResidual(nn.Module):
    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.drop = nn.Dropout(0.3)
        self.proj = nn.Linear(in_dim, num_classes)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.drop(x))


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, classes, mean, std, _ = u4s.load_universal_v4(u4s.DEFAULT_V4_DIR, device)
    v43_s0 = models[0]
    elec_mask = v4._allowed_mask_vec("electricity", classes)

    # Gather 33 real electricity train + 5 Blind v1 video paths
    ann_r33 = json.loads(real33.ANN_REAL33.read_text(encoding="utf-8"))
    r33_root = ROOT / ann_r33["root"]
    holdout_r33 = set(ann_r33.get("holdout", []))
    ann_b1 = json.loads(real33.ANN_BLIND_V1.read_text(encoding="utf-8"))
    b1_root = ROOT / ann_b1.get("root", "")

    specs: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for rel in ann_r33["videos"]:
        vid = Path(rel).stem
        if rel in holdout_r33 or vid in holdout_r33 or vid in seen:
            continue
        vp = _find_video_path(vid, r33_root, rel)
        if vp is not None:
            specs.append((vid, vp)); seen.add(vid)
    for rel in ann_b1["videos"]:
        vid = Path(rel).stem
        if vid in seen:
            continue
        vp = _find_video_path(vid, b1_root, rel)
        if vp is not None:
            specs.append((vid, vp)); seen.add(vid)

    print(f"[Gate2] Resolved {len(specs)} electricity videos (train+blind_v1)", flush=True)
    extract_vjepa2_for_videos(specs, device)

    # Load frozen v4.3 logits + labels for train (33) and blind_v1 (5)
    backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
    try:
        elec_real_train, _ = elec_round.load_new_electricity_dataset(
            real33.ANN_REAL33, real33.FEAT_REAL33, backbone, device
        )
    finally:
        backbone.release()

    import exp_v43_hand_motion as hm

    train_items = []
    for v in elec_real_train:
        vid = str(v["id"])
        vj_p = FEAT_DIR / f"{vid}.npz"
        dino_p = real33.FEAT_REAL33 / "dino" / f"{vid}.npz"
        if not (vj_p.is_file() and dino_p.is_file()):
            continue
        with np.load(dino_p, allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        with np.load(vj_p, allow_pickle=False) as z:
            ends, fc, fs = z["ends"], z["chrono"], z["shuffled"]
        times = v["times"]
        logits = hm.precompute_frozen_v43_logits(v43_s0, v["rgb"], g, h, p, times, "electricity", classes, mean, std, device)
        y = np.asarray(v["labels"], dtype=np.int64)
        y_train = np.where(elec_mask[y] > 0, y, -100).astype(np.int64)
        train_items.append({
            "id": vid, "times": times, "logits": logits, "y": y_train,
            "chrono": align_clips_to_times(ends, fc, times),
            "shuffled": align_clips_to_times(ends, fs, times),
        })

    b1_recs = v4._load_elec_blind_recs(real33.ANN_BLIND_V1)
    blind_items = []
    for rec in b1_recs:
        vid = rec["bvid"]
        vj_p = FEAT_DIR / f"{vid}.npz"
        rgb = np.load(real33.FEAT_BLIND_V1 / "rgb" / f"{vid}.npy").astype(np.float32)
        with np.load(real33.FEAT_BLIND_V1 / "dino" / f"{vid}.npz", allow_pickle=False) as d:
            g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
        with np.load(vj_p, allow_pickle=False) as z:
            ends, fc, fs = z["ends"], z["chrono"], z["shuffled"]
        times = served.window_times(len(rgb))
        logits = hm.precompute_frozen_v43_logits(v43_s0, rgb, g, h, p, times, "electricity", classes, mean, std, device)
        blind_items.append({
            "id": vid, "times": times, "logits": logits, "segments": rec["segments"],
            "chrono": align_clips_to_times(ends, fc, times),
            "shuffled": align_clips_to_times(ends, fs, times),
        })

    # Normalize chrono & shuffled from train_items
    for key in ("chrono", "shuffled"):
        all_f = np.concatenate([it[key] for it in train_items], axis=0)
        mu, sd = all_f.mean(0).astype(np.float32), (all_f.std(0) + 1e-6).astype(np.float32)
        for grp in (train_items, blind_items):
            for it in grp:
                it[key] = ((it[key] - mu) / sd).astype(np.float32)

    # Class weights on electricity train
    counts = np.zeros(len(classes), dtype=np.float64)
    for it in train_items:
        valid = it["y"][it["y"] >= 0]
        if len(valid):
            counts += np.bincount(valid, minlength=len(classes))
    w = np.ones(len(classes), dtype=np.float32)
    pres = counts > 0
    w[pres] = (counts[pres] ** -0.5).astype(np.float32)
    w[pres] /= float(w[pres].mean())
    cls_w = torch.from_numpy(np.clip(w, 0.5, 4.0)).to(device)
    mt_single = torch.from_numpy(elec_mask).to(device)

    def _train_linear(key: str) -> ZeroInitLinearResidual:
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        head = ZeroInitLinearResidual(2048, len(classes)).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800)
        head.train()
        for _ in range(800):
            ls, fs, ys = [], [], []
            for _ in range(8):
                it = train_items[int(rng.integers(0, len(train_items)))]
                n = len(it["logits"])
                s = int(rng.integers(0, max(1, n - 64 + 1))) if n > 64 else 0
                e = min(n, s + 64)
                ls.append(it["logits"][s:e]); fs.append(it[key][s:e]); ys.append(it["y"][s:e])
            lt = torch.from_numpy(np.concatenate(ls)).to(device)
            ft = torch.from_numpy(np.concatenate(fs)).to(device)
            yt = torch.from_numpy(np.concatenate(ys)).to(device)
            opt.zero_grad(set_to_none=True)
            out = (lt + head(ft)).masked_fill(mt_single.unsqueeze(0) <= 0.5, -1e4)
            loss = F.cross_entropy(out, yt, weight=cls_w, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
        head.eval()
        return head

    head_shuf = _train_linear("shuffled")
    head_chro = _train_linear("chrono")

    @torch.inference_mode()
    def _eval(head: ZeroInitLinearResidual | None, key: str | None) -> dict[str, float]:
        proto = ev.build_protocol("electricity")
        allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
        vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
        tot_corr = tot_win = grd_hits = grd_tot = 0
        tp_a = fp_a = fn_a = tp_w = fp_w = fn_w = 0
        f50_tp = f50_fp = f50_fn = 0
        for it in blind_items:
            lt = torch.from_numpy(it["logits"]).to(device)
            if head is not None and key is not None:
                lt = lt + head(torch.from_numpy(it[key]).to(device))
            probs = F.softmax(lt.masked_fill(mt_single.unsqueeze(0) <= 0.5, -1e4) / 0.9, dim=-1).cpu().numpy()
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

    print(f"\n=== GATE 2 :: V-JEPA 2 (0.5 Hz) CHRONOLOGICAL vs SHUFFLED ON FROZEN v4.3 (Electricity Blind v1, n={len(blind_items)}) ===")
    print(f"{'Arm':18s} | {'WinAcc':>7s} {'GrdStp':>7s} {'F1@.50':>7s} {'WireF1':>7s} | {'AdjP/R/F1':>18s}")
    print("-" * 74)
    summary = {}
    for name, hd, fk in (("0_frozen_v43", None, None), ("1_vjepa_shuffled", head_shuf, "shuffled"), ("2_vjepa_chrono", head_chro, "chrono")):
        r = _eval(hd, fk)
        summary[name] = r
        print(f"{name:18s} | {r['win_acc']:7.2%} {r['grd']:7.2%} {r['f50']:7.2%} {r['wire_f1']:7.2%} | {r['adj_p']:5.1%}/{r['adj_r']:5.1%}/{r['adj_f1']:5.1%}", flush=True)
    (OUT_ROOT / "gate2_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
