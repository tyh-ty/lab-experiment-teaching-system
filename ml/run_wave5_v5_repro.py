"""Reproduction eval: re-run inference for physics-force-v5-wave5 and microscope-v5-wave5
on the confirm_v2 blind set (3 parallelogram + 2 hooke_spring + 5 microscope videos)
using the exact logic from train_universal_v5.eval_v5_records / universal_v5_serving,
and compare against the numbers recorded in each model's DEPLOYMENT.json benchmarks.

Usage:
    .venv-vla\Scripts\python.exe ml\run_wave5_v5_repro.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import experiment_evaluation as ev
import predict_universal_video as served
import temporal_viterbi_eval as tve
import train_universal_v5 as v5

# ---- paths ----------------------------------------------------------------
CONFIRM_FEAT_DIR = ROOT / "output/confirm-v2-fresh-20261128/features"
VJEPA_FEAT_DIR   = ROOT / "output/vjepa2-v5-20261129/features"
ANN_DIR          = ROOT / "ml/annotations"

TARGETS = {
    "physics-force-v5-wave5": {
        "model_dir": ROOT / "backend/models/physics-force-v5-wave5",
        "experiments": ["parallelogram", "hooke_spring"],
    },
    "microscope-v5-wave5": {
        "model_dir": ROOT / "backend/models/microscope-v5-wave5",
        "experiments": ["microscope"],
    },
}

OUT_PATH = ROOT / "output/wave5-v5-repro-20261128/repro_report.json"


# ---- helpers ---------------------------------------------------------------

def load_confirm_records(exp_id: str) -> list[dict[str, Any]]:
    fp = ANN_DIR / f"_confirm_v2_{exp_id}.json"
    if not fp.is_file():
        return []
    return list(json.loads(fp.read_text(encoding="utf-8")).get("videos", []))


def load_v5_model(model_dir: Path, device: torch.device):
    """Load 5-seed v5 ensemble using same logic as universal_v5_serving.load_universal_v5."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    actions = list(cfg["actions"])
    dilations = tuple(int(d) for d in cfg.get("dilations", (1, 2, 4, 8, 16)))
    with np.load(model_dir / "norm.npz", allow_pickle=False) as norm:
        mean = norm["mean"].astype(np.float32)
        std  = norm["std"].astype(np.float32)
    models = []
    for idx in range(5):
        ckpt = model_dir / f"member-{idx}.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing member weights: {ckpt}")
        mdl = v5.UniversalV5Net(len(actions), dilations=dilations).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=True)
        mdl.load_state_dict(state)
        mdl.eval()
        models.append(mdl)
    return models, actions, mean, std


def load_vjepa_aligned(bvid: str, times: np.ndarray, n_frames: int) -> tuple[np.ndarray, float]:
    """Load V-JEPA2 features and align to window times; return (feats [W,2048], has_vj)."""
    p = VJEPA_FEAT_DIR / f"{bvid}.npz"
    if not p.is_file():
        print(f"  [WARN] V-JEPA2 features missing for {bvid}, setting to zeros")
        return np.zeros((len(times), 2048), dtype=np.float32), 0.0

    with np.load(p, allow_pickle=False) as z:
        ends  = z["ends"].astype(np.int64)
        feats = z["features"].astype(np.float32)

    # Remap dense historical caches (step≤4) onto 0.5 Hz target endpoints (step=10)
    if len(ends) >= 4 and int(np.median(np.diff(ends))) <= 4:
        last_end = max(int(ends[-1]), max(0, n_frames - 1))
        target_ends = np.arange(0, last_end + 1, 10, dtype=np.int64)
        if len(target_ends) == 0 or target_ends[-1] != last_end:
            target_ends = np.append(target_ends, last_end)
        src_idx = np.clip(np.searchsorted(ends, target_ends, side="right") - 1, 0, len(feats) - 1)
        ends  = target_ends
        feats = feats[src_idx]

    clip_times = ends.astype(np.float32) / 5.0
    idx = np.clip(np.searchsorted(clip_times, times, side="right") - 1, 0, len(feats) - 1)
    return feats[idx].astype(np.float32), 1.0


@torch.inference_mode()
def predict_v5(models, bvid: str, rgb: np.ndarray, g: np.ndarray, h: np.ndarray,
               p: np.ndarray, times: np.ndarray, exp_id: str,
               actions: list[str], mean: np.ndarray, std: np.ndarray,
               device: torch.device) -> np.ndarray:
    """Exact replica of train_universal_v5.predict_v5_ensemble."""
    import train_universal_v4 as v4
    import train_hand_context_model as hand
    import train_universal_semantic_model as semantic

    # Build base features [W, 11521]: RGB window (4608) + DINO global (4608) + hand+seen (2304+1)
    x_rgb  = served.window_inputs(rgb, times).astype(np.float32)
    x_dino = semantic.window_inputs({"rgb": g, "times": times}, semantic.ARM).astype(np.float32)
    x_hand = hand.hand_inputs(len(rgb), times, h, p).astype(np.float32)
    base_f = np.concatenate((x_rgb, x_dino, x_hand), axis=1)       # [W, 11521]

    # V-JEPA2 branch
    vj_f, has_vj = load_vjepa_aligned(bvid, times, len(rgb))        # [W, 2048], float
    has_col = np.full((len(times), 1), has_vj, dtype=np.float32)
    win_f = np.concatenate((base_f, vj_f, has_col), axis=1)         # [W, 13570]

    # Normalise
    win_f = ((win_f - mean) / std).astype(np.float32)
    if has_vj <= 0.5:
        win_f[:, 11521:13569] = 0.0

    # Protocol mask
    mask = v4._allowed_mask_vec(exp_id, actions)

    xt = torch.from_numpy(win_f[None, ...]).to(device)
    mt = torch.from_numpy(mask[None, ...]).to(device)

    probs_sum = None
    for mdl in models:
        logits = mdl(xt, mt)[0]
        pr = F.softmax(logits.masked_fill(mt[0].unsqueeze(0) <= 0.5, -1e4) / 0.9, dim=-1).cpu().numpy()
        probs_sum = pr if probs_sum is None else probs_sum + pr
    return probs_sum / float(len(models))   # [W, C]


def eval_experiment(models, exp_id: str, recs: list[dict], actions: list[str],
                    mean: np.ndarray, std: np.ndarray,
                    device: torch.device) -> dict[str, Any]:
    """Exact same metric computation as train_universal_v5.eval_v5_records."""
    if not recs:
        return {"n_videos": 0}

    proto   = ev.build_protocol(exp_id)
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    # DEPLOYMENT.json serving_config: order_penalty=1.0 (overrides default 2.0)
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)

    tot_corr = tot_win = grd_hits = grd_tot = 0
    all_gt, all_pred = [], []
    f25_tp = f25_fp = f25_fn = 0
    f50_tp = f50_fp = f50_fn = 0
    edits = []

    for rec in recs:
        bvid = rec["bvid"]
        t0 = time.perf_counter()
        rgb = np.load(CONFIRM_FEAT_DIR / "rgb" / f"{bvid}.npy").astype(np.float32)
        with np.load(CONFIRM_FEAT_DIR / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
            g = d["global"].astype(np.float32)
            h = d["hand"].astype(np.float32)
            p_hand = d["present"].astype(bool)

        times = served.window_times(len(rgb))
        probs = predict_v5(models, bvid, rgb, g, h, p_hand, times,
                           exp_id, actions, mean, std, device)

        obs = served.recognize(probs, times, actions, allowed,
                               temporal_decoder="viterbi",
                               protocol=proto, viterbi_params=vp)

        gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
        pr_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]

        gt_lbls = [next((s["label"] for s in gt_segs if s["start"] <= t < s["end"]), "background") for t in times]
        pr_lbls = [next((s["label"] for s in pr_segs if s["start"] <= t < s["end"]), "background") for t in times]

        tot_corr += sum(a == b for a, b in zip(gt_lbls, pr_lbls))
        tot_win  += len(times)
        all_gt.extend(gt_lbls);  all_pred.extend(pr_lbls)

        f1s = tve.segment_f1_at_tiou(pr_segs, gt_segs, thresholds=(0.25, 0.50))
        f25_tp += f1s[0.25]["tp"]; f25_fp += f1s[0.25]["fp"]; f25_fn += f1s[0.25]["fn"]
        f50_tp += f1s[0.50]["tp"]; f50_fp += f1s[0.50]["fp"]; f50_fn += f1s[0.50]["fn"]
        edits.append(tve.edit_score(pr_segs, gt_segs))
        sm = tve.time_grounded_step_metrics(pr_segs, gt_segs, proto)
        grd_hits += sm["grounded"]["hit"] + sm["grounded"]["reject"]
        grd_tot  += len(proto["steps"])
        print(f"  [{exp_id}/{bvid}] done in {time.perf_counter()-t0:.2f}s  "
              f"gt_segs={len(gt_segs)} pred_segs={len(pr_segs)}", flush=True)

    target_lbls = sorted(set(allowed) | {"background"})
    cls_f1 = {}
    for lbl in target_lbls:
        tp = sum(a == lbl and b == lbl for a, b in zip(all_gt, all_pred))
        fp = sum(a != lbl and b == lbl for a, b in zip(all_gt, all_pred))
        fn = sum(a == lbl and b != lbl for a, b in zip(all_gt, all_pred))
        cls_f1[lbl] = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    f25 = (2*f25_tp) / (2*f25_tp + f25_fp + f25_fn) if (2*f25_tp + f25_fp + f25_fn) else 0.0
    f50 = (2*f50_tp) / (2*f50_tp + f50_fp + f50_fn) if (2*f50_tp + f50_fp + f50_fn) else 0.0

    return {
        "n_videos": len(recs),
        "bvids":    [r["bvid"] for r in recs],
        "window_acc":     tot_corr / max(tot_win, 1),
        "macro_f1":       float(np.mean(list(cls_f1.values()))),
        "grounded_step":  grd_hits / max(grd_tot, 1),
        "f1@0.25":        f25,
        "f1@0.50":        f50,
        "edit":           float(np.mean(edits)) if edits else 0.0,
        "per_class_f1":   cls_f1,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Repro] device={device}  torch={torch.__version__}", flush=True)

    report: dict[str, Any] = {}

    print()
    print("=" * 90)
    print(f"{'Model':30s} | {'Experiment':15s} | {'n':>2s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print(f"{'':30s} | {'':15s} | {'':>2s} | {'(DEPLOYMENT)':>7s} {'':>7s} {'':>7s} {'':>7s} {'':>7s} {'':>7s}")
    print("-" * 90)

    for model_name, cfg in TARGETS.items():
        model_dir = cfg["model_dir"]
        dep = json.loads((model_dir / "DEPLOYMENT.json").read_text(encoding="utf-8"))
        dep_bm = dep.get("benchmarks", {}).get("confirm_v2_by_experiment", {})

        print(f"\n>>> Loading {model_name} from {model_dir} ...", flush=True)
        t_load = time.perf_counter()
        models, actions, mean, std = load_v5_model(model_dir, device)
        print(f"    Loaded 5-seed ensemble in {time.perf_counter()-t_load:.1f}s", flush=True)

        report[model_name] = {}
        for exp_id in cfg["experiments"]:
            recs = load_confirm_records(exp_id)
            print(f"\n  Evaluating {exp_id} ({len(recs)} videos) ...", flush=True)
            res = eval_experiment(models, exp_id, recs, actions, mean, std, device)
            report[model_name][exp_id] = {"repro": res, "deployment": dep_bm.get(exp_id, {})}

            d = dep_bm.get(exp_id, {})
            r = res
            # Print reproduced row
            print(f"  {model_name:30s} | {exp_id:15s} | {r['n_videos']:2d} | "
                  f"{r['window_acc']:7.4f} {r['macro_f1']:7.4f} {r['grounded_step']:7.4f} "
                  f"{r['f1@0.25']:7.4f} {r['f1@0.50']:7.4f} {r['edit']:7.4f}  <-- repro",
                  flush=True)
            if d:
                print(f"  {'':30s} | {exp_id:15s} | {'':2s} | "
                      f"{d.get('window_acc',0):7.4f} {d.get('macro_f1',0):7.4f} {d.get('grounded_step',0):7.4f} "
                      f"{d.get('f1@0.25',0):7.4f} {d.get('f1@0.50',0):7.4f} {d.get('edit',0):7.4f}  <-- DEPLOYMENT.json",
                      flush=True)
                delta_wa = r["window_acc"] - d.get("window_acc", 0)
                print(f"  {'':30s}   delta WinAcc = {delta_wa:+.4f} ({delta_wa*100:+.2f}pp)", flush=True)

        # Free GPU memory before loading next model
        del models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save full report
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Final comparison table -------------------------------------------
    print()
    print("=" * 90)
    print("FINAL COMPARISON: Reproduced vs DEPLOYMENT.json")
    print(f"{'Model':30s} {'Exp':15s} {'WinAcc_repro':>12s} {'WinAcc_dep':>10s} {'delta':>8s}")
    print("-" * 78)
    all_deltas = []
    for model_name, exps in report.items():
        for exp_id, v in exps.items():
            rr = v["repro"]["window_acc"]
            rd = v["deployment"].get("window_acc", None)
            if rd is not None:
                delta = rr - rd
                all_deltas.append(abs(delta))
                flag = "  OK" if abs(delta) <= 0.05 else "  ** DIFF > 5pp **"
                print(f"{model_name:30s} {exp_id:15s} {rr:12.4f} {rd:10.4f} {delta:+8.4f}{flag}")
            else:
                print(f"{model_name:30s} {exp_id:15s} {rr:12.4f} {'N/A':>10s} {'N/A':>8s}")
    if all_deltas:
        print(f"\nMax |delta| = {max(all_deltas):.4f} ({max(all_deltas)*100:.2f}pp)")
        print(f"Mean |delta| = {sum(all_deltas)/len(all_deltas):.4f} ({sum(all_deltas)/len(all_deltas)*100:.2f}pp)")
    print(f"\nFull report saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
