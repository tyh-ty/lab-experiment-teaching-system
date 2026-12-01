"""第 20 步附：验证 `--legacy-as-default` 回退入口能真正复现旧常数与既有数值。

做法：在临时目录生成回退配置（不碰提交的默认），读取其 served 生效值，再用这组常数 +
纯 v3 概率（59/78 那组数值的原始前提）重跑 19/17 段步骤与四组窗口，与记录值逐项比对。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import audit_v3_dino_blend as audit
import cv_postprocess as cv
import hand_reliability_gate as gate
import postprocess_defaults
import predict_universal_video as served
import train_universal_semantic_model as semantic
from train_temporal_segmentation import (
    SUSPECT_SOURCES,
    allowed_for,
    window_head_probabilities,
)

CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"
RECORDED = {"steps_19": "59/78", "steps_17": "51/68", "miss_false": "14/5",
            "windows": {"pendulum_6": 52.83, "pendulum_4": 46.67, "other_15": 52.53, "page_13": 57.22}}
DUPLICATE_HELDOUT = {"BV16Q7wzTEHB-independent", "BV13HmhBxELP-independent"}
ACTIONS = semantic.ACTIONS


def summarize(rows: list[dict]) -> dict:
    flat = [(row["experiment"], step) for row in rows for step in row["steps"]]
    hit = sum(1 for _, s in flat if s["truth"] and s["detected"])
    miss = sum(1 for _, s in flat if s["truth"] and not s["detected"])
    false = sum(1 for _, s in flat if not s["truth"] and s["detected"])
    reject = sum(1 for _, s in flat if not s["truth"] and not s["detected"])
    return {"agree": hit + reject, "steps": len(flat), "hit": hit, "miss": miss, "false": false, "reject": reject}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102/default-path-20261103")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    semantic.rgb_features = gate.cached_rgb

    tempdir = Path(tempfile.mkdtemp(prefix="dsh-rollback-verify-"))
    try:
        target = tempdir / "rollback.json"
        subprocess.run([sys.executable, "-m", "ml.postprocess_defaults", "--write", "--target", str(target),
                        "--legacy-as-default"], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
        rolled = postprocess_defaults.serve(path=target)
        rolled_name = postprocess_defaults.load(target)["served_name"]
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)

    _, annotated = semantic.annotated_videos(None, device)
    _, pendulum = semantic.pendulum_videos(None, device)
    steps_map = audit.steps.EXPERIMENT_BY_VIDEO
    experiments = {v["id"]: "mechanics" for v in pendulum}
    experiments.update({v["id"]: steps_map[v["id"]] for v in annotated if v["id"] in steps_map})
    step_videos = [v for v in annotated if v["id"] in steps_map] + list(pendulum)

    head, _ = served.load_members(served.MODEL_DIR, device)
    params = cv.PostParams(**asdict(rolled))
    rows = []
    for video in step_videos:
        times = served.window_times(len(video["rgb"]))
        p = window_head_probabilities(head, {"rgb": video["rgb"], "times": times}, device)
        with cv.served_constants(params):
            steps_mod = gate.steps
            steps_mod.classify = lambda _rgb, _members, _device, p=p, t=times: (p, t)
            rows.append(steps_mod.evaluate_video(video, experiments[video["id"]], [], device, ACTIONS))
    steps_19 = summarize(rows)
    steps_17 = summarize([row for row in rows if row["video"] not in DUPLICATE_HELDOUT])

    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in steps_map]
    clean_pendulum = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    scopes = {"pendulum_6": (pendulum, "bench"), "pendulum_4": (clean_pendulum, "bench"),
              "other_15": (independent, "raw"), "page_13": (mapped, "page")}
    windows = {}
    with np.load(CACHE, allow_pickle=False) as cache:
        for name, (group, kind) in scopes.items():
            truths, predictions = [], []
            for video in group:
                p = cache[f"test_{video['id']}_v3"].astype(np.float64)
                if kind == "bench":
                    p = audit.bench_mask(p)
                    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
                elif kind == "page":
                    p = served.restrict(p, ACTIONS, allowed_for(steps_map[video["id"]]))
                p = cv.smooth_windows(p, cv.windows_for_stride(rolled.smoothing_windows,
                                                               cv.stride_of(video["times"])))
                truths.append(video["labels"])
                predictions.append(p.argmax(1))
            y = np.concatenate(truths)
            pred = np.concatenate(predictions)
            windows[name] = round(float((pred == y).mean()) * 100, 2)

    matches = {
        "steps_19": f"{steps_19['agree']}/{steps_19['steps']}" == RECORDED["steps_19"],
        "steps_17": f"{steps_17['agree']}/{steps_17['steps']}" == RECORDED["steps_17"],
        "miss_false": f"{steps_19['miss']}/{steps_19['false']}" == RECORDED["miss_false"],
        "windows": all(abs(windows[k] - v) < 0.005 for k, v in RECORDED["windows"].items()),
    }
    payload = {"rollback_served": rolled_name, "rollback_effective": rolled.as_dict(),
               "reproduced": {"steps_19": f"{steps_19['agree']}/{steps_19['steps']}",
                              "steps_17": f"{steps_17['agree']}/{steps_17['steps']}",
                              "miss_false": f"{steps_19['miss']}/{steps_19['false']}",
                              "windows": windows,
                              "hit": steps_19["hit"], "balanced": round(0.5 * (steps_19["hit"] / 62 + steps_19["reject"] / 16), 4)},
               "recorded": RECORDED, "match": matches, "all_match": all(matches.values()),
               "note": "59/78 这组是在纯 v3 动作模型下记录的；模型默认切成 0.58 融合后，只回退后处理会给 61/78。"}
    (args.output / "rollback-verify.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
