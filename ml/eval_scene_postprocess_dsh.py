"""三列对比：旧常数 | 当前默认(selected) | 分场景(scene)，服务端口径。

分场景规则来自 ml/config/postprocess-default.json 的 scenes 块（由 selection.json 组合生成）：
单摆 mechanics = 保留旧平滑跨度(5) + 门限 0.4 + 最短段 1.0；其余 = CV 新常数(1/0.4/1.0)。

只读缓存概率与标注；不训练、不改他人文件、不动线上默认（served=legacy）。
"""

from __future__ import annotations

import argparse
import json
import sys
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
import postprocess_defaults as defaults
import predict_universal_video as served
import train_universal_semantic_model as semantic
from postprocess_defaults import legacy_params, scene_of, scene_params
from train_temporal_segmentation import (
    SUSPECT_SOURCES,
    allowed_for,
    window_head_probabilities,
)

CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"
DUPLICATE_HELDOUT = {"BV16Q7wzTEHB-independent", "BV13HmhBxELP-independent"}
NAMED_NEGATIVE = {"BV1PE411T7dT", "microscope-3-BV1uZ4y117Um", "dna-6-BV1V17czpEgB"}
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
            "reject": reject, "recall": round(hit / max(hit + miss, 1), 4),
            "specificity": round(reject / max(false + reject, 1), 4),
            "balanced_accuracy": round(0.5 * (hit / max(hit + miss, 1) + reject / max(false + reject, 1)), 4),
            "pendulum_agree": sum(1 for _, _, s in pendulum if s["truth"] == s["detected"]),
            "pendulum_total": len(pendulum),
            "non_pendulum_agree": sum(1 for _, exp, s in flat if exp != "mechanics" and s["truth"] == s["detected"]),
            "non_pendulum_total": sum(1 for _, exp, s in flat if exp != "mechanics"),
            "mean_score_gap": round(float(np.mean(gaps)), 2) if gaps else None,
            "false_steps": [{"video": v, "experiment": e, "step": s["step"]} for v, e, s in flat
                            if (not s["truth"]) and s["detected"]]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102/scene-postprocess")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    semantic.rgb_features = gate.cached_rgb

    _, annotated = semantic.annotated_videos(None, device)
    _, pendulum = semantic.pendulum_videos(None, device)
    steps_map = audit.steps.EXPERIMENT_BY_VIDEO
    experiments = {v["id"]: "mechanics" for v in pendulum}
    experiments.update({v["id"]: steps_map[v["id"]] for v in annotated if v["id"] in steps_map})
    step_videos = [v for v in annotated if v["id"] in steps_map] + list(pendulum)

    head, _ = served.load_members(served.MODEL_DIR, device)
    window_probabilities = {}
    with np.load(CACHE, allow_pickle=False) as cache:
        for video in annotated + pendulum:
            window_probabilities[video["id"]] = cache[f"test_{video['id']}_v3"].astype(np.float64)
    step_probabilities, step_times = {}, {}
    for video in step_videos:
        step_times[video["id"]] = served.window_times(len(video["rgb"]))
        step_probabilities[video["id"]] = window_head_probabilities(
            head, {"rgb": video["rgb"], "times": step_times[video["id"]]}, device)

    legacy = legacy_params()
    selected = defaults.default_params()
    middle = defaults.PostprocessDefaults(smoothing_windows=legacy.smoothing_windows,
                                          background_bias=selected.background_bias,
                                          minimum_confidence=selected.minimum_confidence,
                                          minimum_segment_seconds=selected.minimum_segment_seconds)
    arms = {"legacy": legacy, "selected": selected, "scene": None, "middle": middle}

    def params_for(arm: str, experiment: str):
        if arm == "scene":
            return scene_params(scene_of(experiment))
        return arms[arm]

    results = {}
    for arm in arms:
        rows = []
        for video in step_videos:
            experiment = experiments[video["id"]]
            params = params_for(arm, experiment)
            with cv.served_constants(cv.PostParams(**asdict(params))):
                steps_mod = gate.steps
                p, times = step_probabilities[video["id"]], step_times[video["id"]]
                steps_mod.classify = lambda _rgb, _members, _device, p=p, t=times: (p, t)
                rows.append(steps_mod.evaluate_video(video, experiment, [], device, ACTIONS))
        results[arm] = {"steps_19": summarize(rows),
                        "steps_17": summarize([row for row in rows if row["video"] not in DUPLICATE_HELDOUT])}

    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in steps_map]
    clean_pendulum = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    scopes = {"pendulum_6": (pendulum, "bench"), "pendulum_4": (clean_pendulum, "bench"),
              "other_15": (independent, "raw"), "page_13": (mapped, "page")}
    windows = {}
    for arm in arms:
        windows[arm] = {}
        for scope, (group, kind) in scopes.items():
            truths, predictions = [], []
            for video in group:
                params = params_for(arm, experiments.get(video["id"], "mechanics" if video in pendulum else "unknown"))
                p = window_probabilities[video["id"]].copy()
                if kind == "bench":
                    p = audit.bench_mask(p)
                    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
                elif kind == "page":
                    p = served.restrict(p, ACTIONS, allowed_for(steps_map[video["id"]]))
                p = cv.smooth_windows(p, cv.windows_for_stride(params.smoothing_windows,
                                                               cv.stride_of(video["times"])))
                truths.append(video["labels"])
                predictions.append(p.argmax(1))
            y = np.concatenate(truths)
            pred = np.concatenate(predictions)
            windows[arm][scope] = {"windows": len(y), "accuracy": round(float((pred == y).mean()), 4)}

    payload = {"arms": {"legacy": legacy.as_dict(), "selected": selected.as_dict(),
                        "scene": {name: scene_params(name).as_dict() for name in ("mechanics", "default")}},
               "served_mode": defaults.load()["served_name"],
               "served_effective": defaults.serve().as_dict(),
               "results": results, "windows": windows,
               "named_negative_videos": sorted(NAMED_NEGATIVE),
               "notes": {"scene_rule": "mechanics 保留旧平滑(5)+CV 门限/最短段；其余全用 CV 新常数",
                         "served": "线上仍是 legacy，本轮只做默认选择与验证"}}
    (args.output / "three-column.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float),
                                                   encoding="utf-8")

    lines = ["# 后处理三列对比：旧常数 | 当前默认 | 分场景", "",
             f"- 旧常数(legacy)：{legacy.as_dict()}",
             f"- 当前默认(selected)：{selected.as_dict()}",
             f"- 分场景(scene)：mechanics {scene_params('mechanics').as_dict()}；default {scene_params('default').as_dict()}",
             f"- 线上实际生效：served={defaults.load()['served_name']} → {defaults.serve().as_dict()}", ""]
    for scope in ("steps_19", "steps_17"):
        lines += [f"## {scope}", "",
                  "| 指标 | legacy | selected | scene |", "|---|---:|---:|---:|"]
        keys = [("一致率", lambda a: f"{a['agree']}/{a['steps']} = {a['accuracy'] * 100:.2f}%"),
                ("命中/漏检/误检", lambda a: f"{a['hit']} / {a['miss']} / {a['false']}"),
                ("单摆 / 非单摆", lambda a: f"{a['pendulum_agree']}/{a['pendulum_total']} · "
                                         f"{a['non_pendulum_agree']}/{a['non_pendulum_total']}"),
                ("平衡准确率", lambda a: f"{a['balanced_accuracy'] * 100:.2f}%"),
                ("评分偏差", lambda a: str(a["mean_score_gap"]))]
        for label, fn in keys:
            lines.append(f"| {label} | {fn(results['legacy'][scope])} | {fn(results['selected'][scope])} | "
                         f"{fn(results['scene'][scope])} |")
        lines.append("")
    lines += ["## 四组窗口准确率（服务端平滑后）", "", "| 口径 | legacy | selected | scene |", "|---|---:|---:|---:|"]
    for scope in scopes:
        lines.append(f"| {scope} | {windows['legacy'][scope]['accuracy'] * 100:.2f}% | "
                     f"{windows['selected'][scope]['accuracy'] * 100:.2f}% | "
                     f"{windows['scene'][scope]['accuracy'] * 100:.2f}% |")
    lines += ["", "## 第 13 步列出的受负面影响视频是否被修掉", "",
              "| 视频 | legacy 误检 | selected 误检 | scene 误检 |", "|---|---|---|---|"]
    for video in sorted(NAMED_NEGATIVE):
        cells = []
        for arm in arms:
            hits = [row for scope in ("steps_19", "steps_17")
                    for row in results[arm][scope]["false_steps"] if row["video"] == video]
            cells.append(len(hits) if scope == "steps_19" else "")
        lines.append(f"| {video} | {cells[0]} | {cells[1]} | {cells[2]} |")
    (args.output / "three-column.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    for arm in arms:
        item = results[arm]
        print(f"{arm:9s} steps19 {item['steps_19']['agree']}/{item['steps_19']['steps']} "
              f"steps17 {item['steps_17']['agree']}/{item['steps_17']['steps']} "
              f"hit/miss/false {item['steps_19']['hit']}/{item['steps_19']['miss']}/{item['steps_19']['false']} "
              f"pend {item['steps_19']['pendulum_agree']}/{item['steps_19']['pendulum_total']} "
              f"bal {item['steps_19']['balanced_accuracy']:.4f}")
        print("   window", {k: round(v["accuracy"] * 100, 2) for k, v in windows[arm].items()})
        print("   false steps:", [(r["video"], r["step"]) for r in item["steps_19"]["false_steps"]])


if __name__ == "__main__":
    main()
