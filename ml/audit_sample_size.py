"""Audit sample sizes and 95% CI for confirm_v2 test sets."""
from __future__ import annotations
import json, numpy as np
from pathlib import Path
from math import sqrt

ROOT = Path(__file__).resolve().parents[1]

def wilson_ci(acc, n):
    z = 1.96
    p = acc
    denom = 1 + z**2/n
    center = (p + z**2/(2*n)) / denom
    margin = z * sqrt(p*(1-p)/n + z**2/(4*n**2)) / denom
    return center - margin, center + margin

exps = {
    'parallelogram':  (3, 0.773481),
    'hooke_spring':   (2, 0.570188),
    'microscope':     (5, 0.72238),
    'dna':            (5, 0.56715),
    'thermodynamics': (3, 0.638278),
    'titration':      (2, 0.517211),
}

feat_dir = ROOT / "output/confirm-v2-fresh-20261128/features/rgb"
ann_dir  = ROOT / "ml/annotations"

print("Window-level N is large, but VIDEO-level sample is tiny.")
print()
print(f"{'Exp':15s} {'n_vids':>7s} {'WinAcc':>8s} {'Win N':>8s} {'95% CI (window)':>22s} {'half-width':>10s}")
print("-" * 80)
for exp_id, (n_vids, win_acc) in exps.items():
    ann = json.loads((ann_dir / ("_confirm_v2_" + exp_id + ".json")).read_text(encoding="utf-8"))
    total_win = 0
    for v in ann.get("videos", []):
        rgb_p = feat_dir / (v["bvid"] + ".npy")
        if rgb_p.exists():
            total_win += int(np.load(rgb_p).shape[0])
    lo, hi = wilson_ci(win_acc, total_win)
    hw = (hi - lo) / 2
    print(f"{exp_id:15s} {n_vids:7d} {win_acc:8.2%} {total_win:8d} {lo:8.2%} – {hi:8.2%}       {hw:7.2%}")

print()
print("NOTE: Wilson CI is for window-level binomial, not video-level.")
print("Video-level variance is much higher (3 videos -> unquantifiable confidence interval).")
print()

# Check if any experiment has ZERO videos in a category -- would inflate certain metrics
print("Checking per-class distribution (write_record vs other classes) in GT annotations:")
for exp_id in ('parallelogram', 'hooke_spring', 'microscope'):
    ann = json.loads((ann_dir / ("_confirm_v2_" + exp_id + ".json")).read_text(encoding="utf-8"))
    label_counts = {}
    for v in ann.get("videos", []):
        for seg in v.get("segments", []):
            lbl = str(seg[2]) if isinstance(seg, (list, tuple)) else str(seg.get("label","?"))
            label_counts[lbl] = label_counts.get(lbl, 0) + 1
    print(f"  {exp_id}: {label_counts}")
