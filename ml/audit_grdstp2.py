"""Investigate reject steps in microscope GrdStp to understand the GrdStp inflation mechanism."""
from __future__ import annotations
import json, sys, numpy as np
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml","backend"):
    if str(ROOT/sub) not in sys.path:
        sys.path.insert(0, str(ROOT/sub))

import experiment_evaluation as ev, temporal_viterbi_eval as tve, predict_universal_video as served
import train_universal_v5 as v5
from run_wave5_v5_repro import predict_v5

dep_dir = ROOT / "backend/models/microscope-v5-wave5"
feat_dir = ROOT / "output/confirm-v2-fresh-20261128/features"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cfg = json.loads((dep_dir/"config.json").read_text(encoding="utf-8"))
actions = list(cfg["actions"])
with np.load(dep_dir/"norm.npz") as z:
    mean = z["mean"].astype(np.float32); std = z["std"].astype(np.float32)
models = []
for i in range(5):
    mdl = v5.UniversalV5Net(len(actions),(1,2,4,8,16)).to(device)
    mdl.load_state_dict(torch.load(dep_dir/f"member-{i}.pt", map_location=device, weights_only=True))
    mdl.eval(); models.append(mdl)

ann = json.loads((ROOT/"ml/annotations/_confirm_v2_microscope.json").read_text(encoding="utf-8"))
proto = ev.build_protocol("microscope")
allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)

print("Microscope protocol steps:")
for s in proto["steps"]:
    print(f"  {s['id']}: acceptedLabels={s['acceptedLabels']}")
print()

for rec in ann["videos"]:
    bvid = rec["bvid"]
    rgb = np.load(feat_dir/"rgb"/(bvid+".npy")).astype(np.float32)
    with np.load(feat_dir/"dino"/(bvid+".npz"), allow_pickle=False) as d:
        g = d["global"].astype(np.float32)
        h = d["hand"].astype(np.float32)
        p = d["present"].astype(bool)
    times = served.window_times(len(rgb))
    probs = predict_v5(models, bvid, rgb, g, h, p, times, "microscope", actions, mean, std, device)
    obs = served.recognize(probs, times, actions, allowed,
                           temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
    gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
    pr_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]

    sm = tve.time_grounded_step_metrics(pr_segs, gt_segs, proto)
    grd = sm["grounded"]
    leg = sm["legacy"]

    print(f"Video {bvid}:")
    print(f"  GT segments: {[(s['label'], round(s['start'],1), round(s['end'],1)) for s in gt_segs]}")
    print(f"  Pred segments: {[(s['label'], round(s['start'],1), round(s['end'],1)) for s in pr_segs]}")
    print(f"  hit={grd['hit']} miss={grd['miss']} false={grd['false']} reject={grd['reject']} wrong_time={grd['wrong_time_hits']}")
    for row in sm["steps"]:
        status = "HIT" if row["grounded_hit"] else ("REJECT" if (not row["truth"] and not row["legacy_detected"]) else ("MISS" if row["truth"] and not row["legacy_detected"] else "FALSE"))
        print(f"    step {row['step_id']:8s} truth={row['truth']} pred={row['legacy_detected']} gt_s={row['gt_seconds']:.1f}s pred_s={row['pred_seconds']:.1f}s => {status}")
    reported = (grd["hit"] + grd["reject"]) / len(proto["steps"])
    pure_recall = grd["hit"] / max(leg["hit"] + leg["miss"], 1)
    print(f"  Reported GrdStp = {reported:.3f}   Pure recall = {pure_recall:.3f}   DELTA = {reported-pure_recall:+.3f}")
    print()
