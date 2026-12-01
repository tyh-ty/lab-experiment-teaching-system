"""Audit GrdStp metric calculation: check whether hit+reject formulation inflates scores."""
from __future__ import annotations
import json, sys, numpy as np
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml","backend"):
    if str(ROOT/sub) not in sys.path:
        sys.path.insert(0, str(ROOT/sub))

import experiment_evaluation as ev, temporal_viterbi_eval as tve, predict_universal_video as served
import train_universal_v5 as v5
from run_wave5_v5_repro import predict_v5

dep_dir = ROOT / "backend/models/physics-force-v5-wave5"
feat_dir = ROOT / "output/confirm-v2-fresh-20261128/features"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cfg = json.loads((dep_dir/"config.json").read_text(encoding="utf-8"))
actions = list(cfg["actions"])
with np.load(dep_dir/"norm.npz") as z:
    mean = z["mean"].astype(np.float32); std = z["std"].astype(np.float32)

models = []
for i in range(5):
    mdl = v5.UniversalV5Net(len(actions),(1,2,4,8,16)).to(device)
    mdl.load_state_dict(torch.load(dep_dir/f"member-{i}.pt",map_location=device,weights_only=True))
    mdl.eval(); models.append(mdl)

for exp_id in ("parallelogram","hooke_spring","microscope"):
    ann = json.loads(Path(ROOT/f"ml/annotations/_confirm_v2_{exp_id}.json").read_text(encoding="utf-8"))
    recs = ann["videos"]
    proto = ev.build_protocol(exp_id)
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
    n_steps = len(proto["steps"])

    total_hit = total_reject = total_miss = total_false = total_wrong_time = 0
    print(f"\n=== {exp_id} ({len(recs)} videos, {n_steps} protocol steps) ===")
    for rec in recs:
        bvid = rec["bvid"]
        rgb = np.load(feat_dir/"rgb"/(bvid+".npy")).astype(np.float32)
        with np.load(feat_dir/"dino"/(bvid+".npz"), allow_pickle=False) as d:
            g = d["global"].astype(np.float32)
            h = d["hand"].astype(np.float32)
            p = d["present"].astype(bool)
        times = served.window_times(len(rgb))
        probs = predict_v5(models, bvid, rgb, g, h, p, times, exp_id, actions, mean, std, device)
        obs = served.recognize(probs, times, actions, allowed,
                               temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
        gt_segs = [{"label": str(s[2]), "start": float(s[0]), "end": float(s[1])} for s in rec["segments"]]
        pr_segs = [{"label": o["label"], "start": float(o["start"]), "end": float(o["end"])} for o in obs]
        sm = tve.time_grounded_step_metrics(pr_segs, gt_segs, proto)
        grd = sm["grounded"]
        leg = sm["legacy"]
        hit = grd["hit"]; rej = grd["reject"]
        miss = grd["miss"]; false_ = grd["false"]
        wrong = grd["wrong_time_hits"]
        total_hit += hit; total_reject += rej
        total_miss += miss; total_false += false_; total_wrong_time += wrong

        # GrdStp as reported (hit+reject)/n_steps
        reported = (hit + rej) / n_steps
        # Pure recall hit / (hit+miss)  — truth-positive steps
        truth_pos = hit + miss - wrong  # grounded miss = legacy_miss + wrong_time
        # Simpler: legacy hit+miss = truth_pos
        leg_truth = leg["hit"] + leg["miss"]
        pure_recall = hit / max(leg_truth, 1)

        print(f"  {bvid}: hit={hit} miss={miss} false={false_} reject={rej} wrong_time={wrong}")
        print(f"    reported GrdStp = ({hit}+{rej})/{n_steps} = {reported:.3f}")
        print(f"    pure recall     = {hit}/{leg_truth} = {pure_recall:.3f}")

    # aggregate
    total_n = len(recs) * n_steps
    agg_reported = (total_hit + total_reject) / total_n
    # for pure recall aggregate
    total_legacy_tp = total_hit + total_miss - total_wrong_time
    # Note: in eval_v5_records, grd_tot = len(proto["steps"]) per video (same as n_steps)
    # and total wrong_time is absorbed into miss in the grounded dict
    # Recompute properly
    print(f"\n  AGGREGATE:")
    print(f"  hit={total_hit} reject={total_reject} miss={total_miss} false={total_false} wrong_time={total_wrong_time}")
    print(f"  reported GrdStp = ({total_hit}+{total_reject})/{total_n} = {agg_reported:.4f}")
