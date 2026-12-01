"""第 20 步：在「动作模型默认 = v3+DINO 0.58 融合」的新前提下，重跑默认路径评测并验证回退入口。

默认路径 = 动作模型默认（ml/config/action-model-default.json，只读）+ 后处理默认（ml/config/
postprocess-default.json 的 served=legacy）。全程不手传参。

只读他人的配置与特征缓存；不训练、不改他人文件、不改提交的默认。产物写到本目录。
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
import blend_defaults
import cv_postprocess as cv
import hand_reliability_gate as gate
import postprocess_defaults
import predict_universal_video as served
import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm
from postprocess_defaults import legacy_params
from train_temporal_segmentation import (
    SUSPECT_SOURCES,
    allowed_for,
    window_head_probabilities,
)

CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"
DINO_WORK = ROOT / "output/dinov2-20261102"
HAND_WORK = ROOT / "output/hand-crop-20261102"
DUPLICATE_HELDOUT = {"BV16Q7wzTEHB-independent", "BV13HmhBxELP-independent"}
ACTIONS = semantic.ACTIONS


def summarize(rows: list[dict]) -> dict:
    flat = [(row["video"], row["experiment"], step) for row in rows for step in row["steps"]]
    hit = sum(1 for _, _, s in flat if s["truth"] and s["detected"])
    miss = sum(1 for _, _, s in flat if s["truth"] and not s["detected"])
    false = sum(1 for _, _, s in flat if not s["truth"] and s["detected"])
    reject = sum(1 for _, _, s in flat if not s["truth"] and not s["detected"])
    pendulum = [(v, e, s) for v, e, s in flat if e == "mechanics"]
    scored = [row for row in rows if row["auto_score"] is not None]
    gaps = [abs(row["auto_score"] - row["label_score"]) for row in scored]
    return {"videos": len(rows), "steps": len(flat), "agree": hit + reject,
            "accuracy": round((hit + reject) / len(flat), 4), "hit": hit, "miss": miss, "false": false,
            "reject": reject,
            "balanced_accuracy": round(0.5 * (hit / max(hit + miss, 1) + reject / max(false + reject, 1)), 4),
            "pendulum_agree": sum(1 for _, _, s in pendulum if s["truth"] == s["detected"]),
            "pendulum_total": len(pendulum),
            "non_pendulum_agree": sum(1 for _, e, s in flat if e != "mechanics" and s["truth"] == s["detected"]),
            "non_pendulum_total": sum(1 for _, e, s in flat if e != "mechanics"),
            "mean_score_gap": round(float(np.mean(gaps)), 2) if gaps else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102/default-path-20261103")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    semantic.rgb_features = gate.cached_rgb

    model_default = blend_defaults.load_defaults()
    post_default = postprocess_defaults.serve()
    post_mode = postprocess_defaults.load()["served_name"]

    _, annotated = semantic.annotated_videos(None, device)
    _, pendulum = semantic.pendulum_videos(None, device)
    steps_map = audit.steps.EXPERIMENT_BY_VIDEO
    experiments = {v["id"]: "mechanics" for v in pendulum}
    experiments.update({v["id"]: steps_map[v["id"]] for v in annotated if v["id"] in steps_map})
    step_videos = [v for v in annotated if v["id"] in steps_map] + list(pendulum)

    head, _ = served.load_members(served.MODEL_DIR, device)
    members = {arm: load_arm(DINO_WORK / "candidate", arm, device) for arm in ("dino", "dinohand")}
    inputs = dino.Inputs(DINO_WORK / "features", HAND_WORK / "features", annotated + pendulum)
    torch.set_num_threads(4)

    def dino_mean(video: dict) -> np.ndarray:
        return np.mean([dino.probabilities(members[arm], inputs(video, arm), device)
                        for arm in ("dino", "dinohand")], axis=0)

    def blended(p_v3: np.ndarray, p_dino: np.ndarray) -> np.ndarray:
        if model_default.mode == "v3":
            return p_v3
        mixed, _ = served.blend_probabilities(p_v3, p_dino, model_default.blend_weight,
                                              model_default.temperature)
        return mixed

    # ---- A. 默认路径（0.58 融合 + legacy 后处理） ----
    cache_blend_diff, label_grid, step_rows = {}, {}, {}
    with np.load(CACHE, allow_pickle=False) as cache:
        cached_v3 = {v["id"]: cache[f"test_{v['id']}_v3"].astype(np.float64) for v in annotated + pendulum}
        cached_blend = {v["id"]: cache[f"test_{v['id']}_blend_42_58"].astype(np.float64)
                        for v in annotated + pendulum}
    for video in annotated + pendulum:
        p_blend = blended(cached_v3[video["id"]], dino_mean(video))
        cache_blend_diff[video["id"]] = round(float(np.abs(p_blend - cached_blend[video["id"]]).max()), 6)
        label_grid[video["id"]] = p_blend

    default_params = cv.PostParams(**asdict(post_default))
    steps_mod = gate.steps
    for video in step_videos:
        times = served.window_times(len(video["rgb"]))
        p_v3 = window_head_probabilities(head, {"rgb": video["rgb"], "times": times}, device)
        p_blend = blended(p_v3, dino_mean({"rgb": video["rgb"], "times": times}))
        with cv.served_constants(default_params):
            steps_mod.classify = lambda _rgb, _members, _device, p=p_blend, t=times: (p, t)
            step_rows[video["id"]] = steps_mod.evaluate_video(video, experiments[video["id"]], [], device, ACTIONS)
    default_rows = [step_rows[v["id"]] for v in step_videos]

    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in steps_map]
    clean_pendulum = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    scopes = {"pendulum_6": (pendulum, "bench"), "pendulum_4": (clean_pendulum, "bench"),
              "other_15": (independent, "raw"), "page_13": (mapped, "page")}
    windows, windows_v3 = {}, {}
    for name, (group, kind) in scopes.items():
        for label, source in (("default", label_grid), ("v3_reference", cached_v3)):
            truths, predictions = [], []
            for video in group:
                p = source[video["id"]].copy()
                if kind == "bench":
                    p = audit.bench_mask(p)
                    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
                elif kind == "page":
                    p = served.restrict(p, ACTIONS, allowed_for(steps_map[video["id"]]))
                p = cv.smooth_windows(p, cv.windows_for_stride(post_default.smoothing_windows,
                                                               cv.stride_of(video["times"])))
                truths.append(video["labels"])
                predictions.append(p.argmax(1))
            y = np.concatenate(truths)
            pred = np.concatenate(predictions)
            target = windows if label == "default" else windows_v3
            target[name] = {"windows": len(y), "accuracy": round(float((pred == y).mean()), 4)}

    default_summary = {"steps_19": summarize(default_rows),
                       "steps_17": summarize([row for row in default_rows
                                              if row["video"] not in DUPLICATE_HELDOUT])}

    # ---- B. 回退入口验证（写到临时目录，不动提交的默认） ----
    tempdir = Path(tempfile.mkdtemp(prefix="dsh-rollback-"))
    rollback = {}
    try:
        for label, extra in (("legacy_as_default", ["--legacy-as-default"]),
                             ("serve_selected", ["--serve", "selected"])):
            target = tempdir / f"{label}.json"
            cmd = [sys.executable, "-m", "ml.postprocess_defaults", "--write", "--target", str(target), *extra]
            done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
            loaded = postprocess_defaults.load(target)
            rollback[label] = {"command": " ".join(cmd[1:]), "served": loaded["served_name"],
                               "effective": loaded[loaded["served_name"]].as_dict(),
                               "returncode": done.returncode}
    finally:
        shutil.rmtree(tempdir, ignore_errors=True)

    # 用 legacy 与 selected 两组显式常数各评一次，证明切换确实改变结果
    arm_results = {}
    for label, params in (("legacy", legacy_params()), ("selected", postprocess_defaults.default_params())):
        rows = []
        for video in step_videos:
            times = served.window_times(len(video["rgb"]))
            p_v3 = window_head_probabilities(head, {"rgb": video["rgb"], "times": times}, device)
            p_blend = blended(p_v3, dino_mean({"rgb": video["rgb"], "times": times}))
            with cv.served_constants(cv.PostParams(**asdict(params))):
                steps_mod.classify = lambda _rgb, _members, _device, p=p_blend, t=times: (p, t)
                rows.append(steps_mod.evaluate_video(video, experiments[video["id"]], [], device, ACTIONS))
        arm_results[label] = {"steps_19": summarize(rows),
                              "steps_17": summarize([row for row in rows
                                                     if row["video"] not in DUPLICATE_HELDOUT])}

    step17 = json.loads((ROOT / "output/accuracy-caliber-dsh-20261102/scene-postprocess/three-column.json")
                        .read_text(encoding="utf-8"))["results"]
    comparison = {}
    for scope in ("steps_19", "steps_17"):
        comparison[scope] = {
            "step17_legacy_v3only": {k: step17["legacy"][scope][k] for k in ("agree", "steps", "hit", "miss", "false",
                                                                            "balanced_accuracy")},
            "step20_default_blend058": {k: default_summary[scope][k] for k in ("agree", "steps", "hit", "miss",
                                                                             "false", "balanced_accuracy")},
        }

    payload = {
        "default_model": asdict(model_default),
        "default_postprocess": {"served_mode": post_mode, "effective": post_default.as_dict()},
        "window_default": windows,
        "window_v3_reference": windows_v3,
        "steps_default": default_summary,
        "steps_by_arm_under_blend": arm_results,
        "rollback_check": rollback,
        "blend_cache_max_abs_diff": {"max": max(cache_blend_diff.values()),
                                     "per_video": cache_blend_diff},
        "comparison_with_step17": comparison,
        "notes": {"protocol": "默认路径 = 0.58 融合动作模型 + legacy 后处理；不手传参",
                  "labels": "原标签，未应用 claude 的修正副本"},
    }
    (args.output / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float),
                                             encoding="utf-8")

    lines = ["# 默认路径复测（动作模型 = v3+DINO 0.58，后处理 = legacy）", "",
             f"- 动作模型默认：{asdict(model_default)}",
             f"- 后处理默认：served={post_mode} → {post_default.as_dict()}", "",
             "## 1. 四组窗口准确率", "",
             "| 口径 | 默认路径（0.58 融合） | v3 参照（第17步同口径） | 差 |", "|---|---:|---:|---:|"]
    for name in scopes:
        d, v = windows[name]["accuracy"], windows_v3[name]["accuracy"]
        lines.append(f"| {name} | {d * 100:.2f}% | {v * 100:.2f}% | {(d - v) * 100:+.2f}pp |")
    lines += ["", "## 2. 步骤口径（默认路径 vs 第17步 legacy 列）", "",
              "| 指标 | 第17步 legacy（纯 v3） | 本步默认（0.58 融合） | 差 |", "|---|---:|---:|---:|"]
    for scope in ("steps_19", "steps_17"):
        a = step17["legacy"][scope]
        b = default_summary[scope]
        lines.append(f"| {scope} 一致率 | {a['agree']}/{a['steps']} | {b['agree']}/{b['steps']} | "
                     f"{b['agree'] - a['agree']:+d} |")
        lines.append(f"| {scope} 命中/漏检/误检 | {a['hit']}/{a['miss']}/{a['false']} | "
                     f"{b['hit']}/{b['miss']}/{b['false']} | — |")
        lines.append(f"| {scope} 单摆/非单摆 | {a['pendulum_agree']}/{a['pendulum_total']} · "
                     f"{a['non_pendulum_agree']}/{a['non_pendulum_total']} | "
                     f"{b['pendulum_agree']}/{b['pendulum_total']} · "
                     f"{b['non_pendulum_agree']}/{b['non_pendulum_total']} | — |")
        lines.append(f"| {scope} 平衡准确率 | {a['balanced_accuracy'] * 100:.2f}% | "
                     f"{b['balanced_accuracy'] * 100:.2f}% | — |")
    lines += ["", "## 3. 回退入口验证（临时目录，未改提交的默认）", "",
              "| 场景 | 命令 | served | 生效值 | 返回码 |", "|---|---|---|---|---:|"]
    for label, item in rollback.items():
        lines.append(f"| {label} | `{item['command']}` | {item['served']} | {item['effective']} | {item['returncode']} |")
    lines += ["", "同一融合概率下两种后处理常数的步骤结果（证明切换真的改变数值）：", "",
              "| 常数 | 19 段 | 17 段 | 命中/漏检/误检 |", "|---|---:|---:|---|"]
    for label in ("legacy", "selected"):
        a = arm_results[label]["steps_19"]
        b = arm_results[label]["steps_17"]
        lines.append(f"| {label} | {a['agree']}/{a['steps']} | {b['agree']}/{b['steps']} | "
                     f"{a['hit']}/{a['miss']}/{a['false']} |")
    lines += ["", f"缓存 blend_42_58 与现算 0.58 融合的最大绝对差：{max(cache_blend_diff.values()):.6f}"]
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"default_model": asdict(model_default),
                      "default_postprocess": post_default.as_dict(),
                      "window_default": {k: v["accuracy"] for k, v in windows.items()},
                      "window_v3": {k: v["accuracy"] for k, v in windows_v3.items()},
                      "steps_19": default_summary["steps_19"]["agree"],
                      "steps_17": default_summary["steps_17"]["agree"],
                      "rollback": rollback,
                      "blend_cache_max_abs_diff": max(cache_blend_diff.values())}, ensure_ascii=False, indent=1))
    print("wrote", args.output / "report.md")


if __name__ == "__main__":
    main()
