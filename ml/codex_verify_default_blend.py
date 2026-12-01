"""Reproduce the user-requested default blend with frozen heads, never train or tune.

No model/weight command-line parameters are passed for the selected arm.
The old comparison is pure v3, not an invented 0.44 blend weight.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import audit_v3_dino_blend as audit
import evaluate_universal_steps as steps
import numpy as np
import predict_universal_video as served
import tier1_blind_eval as tier
import torch
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm
from train_hand_context_model import hand_inputs, probabilities
from train_temporal_segmentation import window_head_probabilities

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/codex_accuracy_prior_20261102/default_blend_058"
CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "report.json").exists():
        raise FileExistsError("Completed reproduction exists; choose a fresh OUT")
    # Parse the real CLI with just the required video/work/allowed inputs.
    args = served.build_parser().parse_args(["--video", "test.mp4", "--work-dir", str(OUT), "--allowed", "weigh"])
    if (args.action_model, args.blend_weight, args.blend_temperature, args.redox_bg_adaptive) != (
            served.BLEND_DEFAULTS.mode, served.DEFAULT_BLEND_WEIGHT, served.DEFAULT_BLEND_TEMPERATURE,
            served.BLEND_DEFAULTS.redox_bg_adaptive):
        raise RuntimeError("Environment overrides persisted defaults; remove overrides before default reproduction")
    if args.action_model != "v3_dino_blend" or args.blend_weight != 0.58:
        raise RuntimeError("This reproduction requires the user-requested default v3+DINO 0.58 configuration")
    report = {"mode": args.action_model, "weight": args.blend_weight, "temperature": args.blend_temperature,
              "adoption": "explicit user instruction; evidence grade remains B", "arms": {}}
    with (ROOT / "output/dataset-audit-20261102-claude/split.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "heldout"]
    with np.load(CACHE, allow_pickle=False) as data:
        labels = {r["video_id"]: data[f"labels_{r['video_id']}"] for r in rows}
        p3 = {key: data[f"test_{key}_v3"] for key in labels}
        # Cache stores sharpened DINO. Invert its recorded T=0.9, not the active default T.
        pd = {}
        for key in labels:
            raw = np.power(np.clip(data[f"test_{key}_dino_candidate"], 1e-8, 1), 0.9)
            pd[key] = raw / raw.sum(1, keepdims=True)
    pendulum = [r["video_id"] for r in rows if "simple-pendulum" in r["frames_dir"] or "independent" in r["video_id"]]
    clean = [key for key in pendulum if not key.startswith(("BV13HmhBxELP", "BV16Q7wzTEHB"))]
    others = [key for key in labels if key not in pendulum and key != semantic.SAME_SESSION]
    mapped = [key for key in others if key in steps.EXPERIMENT_BY_VIDEO]
    scopes = {"pendulum_6": (pendulum, "bench"), "pendulum_4": (clean, "bench"),
              "other_15": (others, "raw"), "page_13": (mapped, "page")}
    raw_arms = {"v3_before": p3, "default_058": {k: served.blend_probabilities(p3[k], pd[k])[0] for k in labels}}
    for name, arm in raw_arms.items():
        report["arms"][name] = {"window": {}}
        for scope, (keys, kind) in scopes.items():
            truth = np.concatenate([labels[k] for k in keys])
            selected = [audit.bench_mask(arm[k]) if kind == "bench" else
                        audit.page_mask({"id": k}, arm[k], False) if kind == "page" else arm[k] for k in keys]
            p = np.concatenate(selected)
            report["arms"][name]["window"][scope] = {
                "windows": len(truth), "correct": int((p.argmax(1) == truth).sum()),
                "accuracy": float((p.argmax(1) == truth).mean())}
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    heads, actions = served.load_members(served.MODEL_DIR, device)
    members = {arm: load_arm(served.DINO_CANDIDATE_DIR, arm, device) for arm in ("dino", "dinohand")}

    def on_grid(key: str, rgb: np.ndarray, directory: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        times = served.window_times(len(rgb))
        old = window_head_probabilities(heads, {"rgb": rgb, "times": times}, device)
        with np.load(directory / f"{key}.npz", allow_pickle=False) as data:
            global_rgb, local, present = data["global"], data["hand"], data["present"]
        if len(global_rgb) != len(rgb):
            raise ValueError(f"DINO/RGB misalignment: {key}")
        x = semantic.window_inputs({"rgb": global_rgb, "times": times}, semantic.ARM)
        hx = hand_inputs(len(rgb), times, local, present)
        dino = (probabilities(members["dino"], x, device) + probabilities(members["dinohand"], hx, device)) / 2
        return old, served.blend_probabilities(old, dino)[0], times

    step_rows = {name: {} for name in raw_arms}
    for key in [*mapped, *pendulum]:
        rgb = np.load(semantic.CACHE / f"{key}.npy")
        old, new, times = on_grid(key, rgb, ROOT / "output/dinov2-20261102/features")
        experiment = "mechanics" if key in pendulum else steps.EXPERIMENT_BY_VIDEO[key]
        for name, p in (("v3_before", old), ("default_058", new)):
            steps.classify = lambda _rgb, _members, _device, p=p, t=times: (p, t)
            step_rows[name][key] = steps.evaluate_video({"id": key, "rgb": rgb, "labels": labels[key]},
                                                       experiment, [], device, actions)
        print("Step inference", key, flush=True)
    for name, arm in report["arms"].items():
        arm["steps_19"] = audit.step_summary(step_rows[name])
        arm["steps_17"] = audit.step_summary({k: r for k, r in step_rows[name].items()
                                             if not k.startswith(("BV13HmhBxELP", "BV16Q7wzTEHB"))})
        arm["step_rows"] = step_rows[name]
    for name in raw_arms:
        report["arms"][name]["served_grid_reference4"] = {}
        report["arms"][name]["tier1_per_video"] = {}
    for key in tier.TIER1 + tier.REFERENCE:
        reference = key in tier.REFERENCE
        rgb_dir = semantic.CACHE if reference else tier.FEATURES / "rgb"
        dino_dir = ROOT / "output/dinov2-20261102/features" if reference else tier.FEATURES / "dino"
        rgb = np.load(rgb_dir / f"{key}.npy")
        old, new, times = on_grid(key, rgb, dino_dir)
        segments, _ = tier.official_segments(tier.DATA / key / "action_segments.csv")
        truth = tier.truth_on_grid(times, segments)
        for name, p in (("v3_before", old), ("default_058", new)):
            pred = audit.bench_mask(p).argmax(1)
            row = {"truth": truth.tolist(), "pred": pred.tolist(), "windows": int((truth >= 0).sum()),
                   "correct": int(((truth >= 0) & (truth == pred)).sum())}
            field = "served_grid_reference4" if reference else "tier1_per_video"
            report["arms"][name][field][key] = row
    for name, arm in report["arms"].items():
        for field in ("served_grid_reference4", "tier1_per_video"):
            values = arm[field].values()
            n = sum(v["windows"] for v in values)
            hit = sum(v["correct"] for v in values)
            arm[field + "_pooled"] = {"windows": n, "correct": hit, "accuracy": hit / n}
    earlier = json.loads((tier.OUT / "report.json").read_text(encoding="utf-8"))["candidates"]
    report["reproduction"] = {}
    for name, key in (("v3_before", "v3_reference"), ("default_058", "F_blend_0.58")):
        actual = report["arms"][name]
        expected = earlier[key]
        checks = {"reference4": abs(actual["served_grid_reference4_pooled"]["accuracy"] - expected["reference_heldout4"]["window"]["accuracy"]) < 1e-10,
                  "tier1": actual["tier1_per_video_pooled"]["correct"] == expected["tier1"]["window"]["correct"]}
        report["reproduction"][name] = checks
    if not all(all(checks.values()) for checks in report["reproduction"].values()):
        raise ValueError("Default blend does not reproduce the published frozen-model results")
    report["config_sha256"] = hashlib.sha256((ROOT / "ml/config/action-model-default.json").read_bytes()).hexdigest()
    with (OUT / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({name: {k: v for k, v in arm.items() if k in ("window", "steps_19", "steps_17", "served_grid_reference4_pooled", "tier1_per_video_pooled")}
                      for name, arm in report["arms"].items()}, indent=2))


if __name__ == "__main__":
    main()
