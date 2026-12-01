"""Richer window context for the DINOv2 action head, measured on content-cluster-isolated OOF only.

Diagnosis behind this experiment (2026-11-07):
- The served heads see only video-centered features (frame - video mean) from the past 3 s, so the
  static appearance that tells a balance from a microscope is removed before the classifier.
- The dinohand head gets an all-zero input on the 47% of windows without a detected hand and then
  predicts chromatography/tlc/insert_pin on every one of them (0% accuracy there).

Feature blocks (all computed per video, no labels involved):
  B0 past centered context (= current served layout)
  B1 future centered context + local motion energy (std over +-1.2 s)
  B2 uncentered local appearance (mean over +-1.2 s)
  B3 video-level mean appearance
  B4 hand crops: centered/uncentered context plus presence ratios

Reuses the frozen 3-fold content-cluster split of output/codex_accuracy_prior_20261102/clean_oof.
No held-out, Tier-1 or production configuration is read or written.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

WORK = ROOT / "output/codex_accuracy_prior_20261102/clean_oof"
BASELINE = ROOT / "output/codex_accuracy_prior_20261102/fusion_clean_oof_20261103/verified_inputs/oof.npz"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
FEATURES = ROOT / "output/dinov2-20261102/features"
EXCLUDED_SOURCES = {"BV1dHo6BUEQG", "BV1t54y1j7pr", "BV12c411S7Hw", "BV1WmUHYcEtt"}
RGB_FPS = 5
PAST = 3 * np.arange(5, -1, -1)
FUTURE = 3 * np.arange(0, 6)
LOCAL = np.array([-6, -4, -2, 0, 2, 4, 6])
SEED = 20261107


def dino_blocks(global_seq: np.ndarray, hand: np.ndarray, present: np.ndarray, times: np.ndarray) -> dict:
    n = len(global_seq)
    v_mean = global_seq.mean(0, keepdims=True)
    centered = global_seq - v_mean
    ends = np.minimum((times * RGB_FPS).astype(int), n - 1)
    past = np.clip(ends[:, None] - PAST, 0, n - 1)
    future = np.clip(ends[:, None] + FUTURE, 0, n - 1)
    local = np.clip(ends[:, None] + LOCAL, 0, n - 1)
    c_past, c_fut, c_loc = centered[past], centered[future], centered[local]
    h_c = np.zeros_like(hand)
    if present.any():
        h_c[present] = hand[present] - hand[present].mean(0)
    h_u = np.where(present[:, None], hand, 0.0)
    hp, hf, hu = h_c[past], h_c[future], h_u[local]
    return {
        "B0": np.concatenate([c_past.mean(1), c_past[:, -1], c_past[:, -1] - c_past[:, 0]], 1),
        "B1": np.concatenate([c_fut.mean(1), c_fut[:, -1] - c_fut[:, 0], c_loc.std(1)], 1),
        "B2": global_seq[local].mean(1),
        "B3": np.broadcast_to(v_mean, (len(times), global_seq.shape[1])),
        "B4": np.concatenate([hp.mean(1), hp[:, -1], hp[:, -1] - hp[:, 0], hf.mean(1), hu.mean(1),
                              present[past].mean(1, keepdims=True), present[local].mean(1, keepdims=True)], 1),
    }


def sample_weights(y: np.ndarray, sources: np.ndarray, class_power: float) -> np.ndarray:
    """Same source x class 1/sqrt balancing as training; class_power=1 reproduces it exactly."""
    w = np.zeros(len(y), np.float64)
    for source in set(sources):
        for label in set(y):
            picked = (sources == source) & (y == label)
            if picked.any():
                w[picked] = 1 / np.sqrt(picked.sum())
    for label in set(y):
        w[y == label] /= w[y == label].sum() ** class_power
    return w / w.sum()


def fit_oof(blocks: dict, names: list[str], y, folds, sources, classes: int, device, *, class_power=1.0,
            steps=180, batch=1024, hidden=384, dropout=0.6, seeds=3) -> np.ndarray:
    out = np.zeros((len(y), classes))
    for fold in range(3):
        tr, va = folds != fold, folds == fold
        xs_tr, xs_va = [], []
        for name in names:
            b_tr = torch.from_numpy(blocks[name][tr]).to(device)
            mean, std = b_tr.mean(0, keepdim=True), b_tr.std(0, keepdim=True) + 1e-6
            xs_tr.append(((b_tr - mean) / std).bfloat16())
            xs_va.append(((torch.from_numpy(blocks[name][va]).to(device) - mean) / std).bfloat16())
            del b_tr
        x_tr, x_va = torch.cat(xs_tr, 1), torch.cat(xs_va, 1)
        del xs_tr, xs_va
        y_tr = torch.from_numpy(y[tr]).long().to(device)
        w = sample_weights(y[tr], sources[tr], class_power)
        probs = np.zeros((int(va.sum()), classes))
        for s in range(seeds):
            seed = SEED + 100 * fold + s
            torch.manual_seed(seed)
            picks = torch.from_numpy(np.random.default_rng(seed).choice(len(w), (steps, batch), p=w)).to(device)
            model = nn.Sequential(nn.Dropout(dropout), nn.Linear(x_tr.shape[1], hidden), nn.LayerNorm(hidden),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, classes)).to(device, torch.bfloat16)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.1, fused=True)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=steps)
            model.train()
            for step in range(steps):
                loss = nn.functional.cross_entropy(model(x_tr[picks[step]]).float(), y_tr[picks[step]],
                                                   label_smoothing=0.1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            model.eval()
            with torch.inference_mode():
                probs += model(x_va).float().softmax(1).cpu().numpy() / seeds
        out[va] = probs
        del x_tr, x_va, y_tr
        torch.cuda.empty_cache()
    return out


def main() -> None:
    import cv_postprocess as cv
    import cv_postprocess_run as post
    import postprocess_defaults as defaults
    import predict_universal_video as served
    from codex_evaluate_clean_fusion import cluster_statistics
    from train_universal_semantic_model import PENDULUM_LABELS, PENDULUM_TO_ACTION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/rich-window-oof-20261107")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with np.load(WORK / "oof.npz", allow_pickle=False) as data:
        ids, y, times, folds = (data[k] for k in ("video", "truth", "time", "fold"))
        actions = data["actions"].tolist()
    with np.load(BASELINE, allow_pickle=False) as data:
        if not np.array_equal(data["video"], ids) or not np.array_equal(data["truth"], y):
            raise ValueError("Baseline OOF rows differ")
        base = {"v3": data["rgb"], "dino": data["dino"], "dinohand": data["dinohand"], "fusion_058": data["fused"]}
        clusters = data["content_cluster"]
    rows = {r["video_id"]: r for r in csv.DictReader(io.StringIO(SPLIT.read_bytes().decode("utf-8-sig")))
            if r["split"] == "train"}
    primary = ~np.isin(ids, [k for k, r in rows.items() if r["source"] in EXCLUDED_SOURCES])
    sources = np.asarray([rows[v]["source"] for v in ids])

    started = time.time()
    blocks = {}
    for key in dict.fromkeys(ids.tolist()):
        mask = ids == key
        with np.load(FEATURES / f"{key}.npz", allow_pickle=False) as d:
            part = dino_blocks(d["global"].astype(np.float32), d["hand"].astype(np.float32),
                               d["present"].astype(bool), times[mask])
        for name, value in part.items():
            if name not in blocks:
                blocks[name] = np.empty((len(y), value.shape[1]), np.float32)
            blocks[name][mask] = value
    print(f"blocks ready {time.time() - started:.1f}s", flush=True)

    pend_keep = sorted(actions.index(PENDULUM_TO_ACTION[label]) for label in PENDULUM_LABELS)
    legacy = cv.PostParams(**defaults.legacy_params().as_dict())
    videos = []
    for key in dict.fromkeys(ids[primary].tolist()):
        experiment = cv.experiment_for(key, rows[key]["frames_dir"], set(post._PROTOCOLS))
        videos.append({"id": key, "mask": ids == key, "experiment": experiment,
                       "allowed": post.allowed_actions(experiment) if experiment else None})

    def evaluate(p: np.ndarray) -> dict:
        yt, pred = y[primary], p[primary].argmax(1)
        masked_hit = masked_n = pend_hit = pend_n = 0
        pairs = []
        for v in videos:
            pv, yv = p[v["mask"]], y[v["mask"]]
            if v["allowed"]:
                masked_hit += int((served.restrict(pv, actions, v["allowed"]).argmax(1) == yv).sum())
                masked_n += len(yv)
            if v["experiment"] == "mechanics":
                pm = np.zeros_like(pv)
                pm[:, pend_keep] = pv[:, pend_keep]
                pend_hit += int((pm.argmax(1) == yv).sum())
                pend_n += len(yv)
            if v["experiment"]:
                pairs += post.oof_steps({"id": v["id"], "times": times[v["mask"]], "labels": yv, "p": pv,
                                         "experiment": v["experiment"], "allowed": v["allowed"]}, legacy, actions)
        tp = sum(t and d for t, d in pairs)
        fn = sum(t and not d for t, d in pairs)
        fp = sum(d and not t for t, d in pairs)
        tn = len(pairs) - tp - fn - fp
        return {"top1": float((pred == yt).mean()),
                "macro_recall": float(np.mean([(pred[yt == c] == c).mean() for c in np.unique(yt)])),
                "video_mean": float(np.mean([(p[v["mask"]].argmax(1) == y[v["mask"]]).mean() for v in videos])),
                "masked_top1": masked_hit / masked_n, "pendulum_top1": pend_hit / pend_n,
                "steps": {"agree": tp + tn, "total": len(pairs), "hit": tp, "miss": fn, "false": fp,
                          "balanced": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))},
                "recall_by_class": {actions[c]: float((pred[yt == c] == c).mean()) for c in np.unique(yt)}}

    candidates = {
        "A0_past_centered_reproduce": (["B0"], 1.0),
        "A1_plus_future_motion": (["B0", "B1"], 1.0),
        "A2_plus_local_appearance": (["B0", "B1", "B2"], 1.0),
        "A3_plus_video_mean": (["B0", "B1", "B2", "B3"], 1.0),
        "A4_plus_hand_no_video_mean": (["B0", "B1", "B2", "B4"], 1.0),
        "A5_full": (["B0", "B1", "B2", "B3", "B4"], 1.0),
    }
    probs = dict(base)
    report = {"windows": int(primary.sum()), "videos": len(videos), "content_clusters": int(len(np.unique(clusters[primary]))),
              "results": {}}
    for name in base:
        report["results"][name] = evaluate(base[name])
    for name, (names, power) in candidates.items():
        t0 = time.time()
        probs[name] = fit_oof(blocks, names, y, folds, sources, len(actions), device, class_power=power,
                              seeds=args.seeds)
        report["results"][name] = evaluate(probs[name])
        r = report["results"][name]
        print(f"{name:30s} top1 {r['top1']:.4f} macro {r['macro_recall']:.4f} masked {r['masked_top1']:.4f} "
              f"pend {r['pendulum_top1']:.4f} steps {r['steps']['agree']}/{r['steps']['total']} "
              f"({time.time() - t0:.0f}s)", flush=True)
    for name in candidates:
        for ref in ("fusion_058", "dino"):
            report["results"][name][f"vs_{ref}_content_clusters"] = cluster_statistics(
                y[primary], probs[ref][primary].argmax(1), probs[name][primary].argmax(1), clusters[primary],
                len(actions))
    np.savez_compressed(args.output / "oof.npz", video=ids, truth=y, time=times, fold=folds, primary=primary,
                        actions=np.asarray(actions), **{k: v.astype(np.float32) for k, v in probs.items()})
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", time.time() - started, flush=True)


if __name__ == "__main__":
    main()
