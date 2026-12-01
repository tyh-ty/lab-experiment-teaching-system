"""用"默认后处理常数"（不手传参）重跑同一套留出集评测，并与改前常数逐项对照。

默认值来自 ml/config/postprocess-default.json（由 selection.json 生成），
`ml/predict_universal_video.py` 在导入时即读取；本脚本不向被测路径传任何参数，
只把 served 常数临时切回 legacy 以生成"改前"一列，改后一列就是默认生效后的行为。

口径（与 claude 报告一致）：
- 窗口：单摆 6 段 / 排除标记后单摆 4 段 / 其他 15 段 / 页面 13 段，分别给"未平滑 argmax"与
  "按服务端平滑跨度重算"两套数（服务端实际走平滑那套）。
- 步骤：19 段 78 步与排除标记后 17 段 68 步的一致率、漏检/误检、单摆/非单摆拆分、评分偏差。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import audit_v3_dino_blend as audit
import cv_postprocess as cv
import hand_reliability_gate as gate
import predict_universal_video as served
import train_universal_semantic_model as semantic
from postprocess_defaults import default_params, legacy_params
from train_temporal_segmentation import (
    SUSPECT_SOURCES,
    allowed_for,
    window_head_probabilities,
)

CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"
CLAUDE_REPORT = ROOT / "output/accuracy-bottleneck-20261102-claude/report.json"
DUPLICATE_HELDOUT = {"BV16Q7wzTEHB-independent", "BV13HmhBxELP-independent"}
ACTIONS = semantic.ACTIONS


def step_rows(head: list, videos: list[dict], experiments: dict, device) -> list[dict]:
    """服务端口径：视频按 0.5 s 步长切窗（与 predict_universal_video.window_times 一致）。"""
    steps = gate.steps
    rows = []
    for video in videos:
        times = served.window_times(len(video["rgb"]))
        p = window_head_probabilities(head, {"rgb": video["rgb"], "times": times}, device)
        steps.classify = lambda _rgb, _members, _device, p=p, t=times: (p, t)
        rows.append(steps.evaluate_video(video, experiments[video["id"]], [], device, ACTIONS))
    return rows


def summarize(rows: list[dict]) -> dict:
    flat = [(row["experiment"], step) for row in rows for step in row["steps"]]
    hit = sum(1 for _, s in flat if s["truth"] and s["detected"])
    miss = sum(1 for _, s in flat if s["truth"] and not s["detected"])
    false = sum(1 for _, s in flat if not s["truth"] and s["detected"])
    reject = sum(1 for _, s in flat if not s["truth"] and not s["detected"])
    pendulum = [(e, s) for e, s in flat if e == "mechanics"]
    scored = [row for row in rows if row["auto_score"] is not None]
    gaps = [abs(row["auto_score"] - row["label_score"]) for row in scored]
    return {"videos": len(rows), "steps": len(flat), "agree": hit + reject,
            "accuracy": round((hit + reject) / len(flat), 4),
            "hit": hit, "miss": miss, "false": false, "reject": reject,
            "pendulum_agree": sum(1 for _, s in pendulum if s["truth"] == s["detected"]),
            "pendulum_total": len(pendulum),
            "pendulum_hit": sum(1 for _, s in pendulum if s["truth"] and s["detected"]),
            "pendulum_miss": sum(1 for _, s in pendulum if s["truth"] and not s["detected"]),
            "pendulum_false": sum(1 for _, s in pendulum if not s["truth"] and s["detected"]),
            "scored": len(scored),
            "gaps": {row["video"]: abs(row["auto_score"] - row["label_score"]) for row in scored},
            "mean_score_gap": round(float(np.mean(gaps)), 4) if gaps else None,
            "within_10_points": sum(1 for g in gaps if g <= 10)}


def window_rows(probabilities: dict, videos: list[dict], kind: str, params, steps_map: dict) -> dict:
    truths, predictions = [], []
    for video in videos:
        p = probabilities[video["id"]].copy()
        if kind == "bench":
            p = audit.bench_mask(p)
            p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
        elif kind == "page":
            p = served.restrict(p, ACTIONS, allowed_for(steps_map[video["id"]]))
        p = cv.smooth_windows(p, cv.windows_for_stride(params.smoothing_windows, cv.stride_of(video["times"])))
        truths.append(video["labels"])
        predictions.append(p.argmax(1))
    y = np.concatenate(truths)
    pred = np.concatenate(predictions)
    return {"windows": len(y), "accuracy": round(float((pred == y).mean()), 4),
            "macro_recall": round(cv.macro_recall(y, pred), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102/default-postprocess")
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

    with np.load(CACHE, allow_pickle=False) as cache:
        probabilities = {v["id"]: cache[f"test_{v['id']}_v3"].astype(np.float64) for v in annotated + pendulum}
    for video in annotated + pendulum:
        assert probabilities[video["id"]].shape == (len(video["labels"]), len(ACTIONS)), video["id"]

    head, _ = served.load_members(served.MODEL_DIR, device)
    default = default_params()
    legacy = legacy_params()
    assert (served.SMOOTHING_WINDOWS, served.MINIMUM_CONFIDENCE, served.MINIMUM_SEGMENT_SECONDS) == (
        legacy.smoothing_windows, legacy.minimum_confidence, legacy.minimum_segment_seconds), \
        "served module should keep the legacy constants unless config served=selected"

    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in steps_map]
    clean_pendulum = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    scopes = {"pendulum_6": (pendulum, "bench"), "pendulum_4": (clean_pendulum, "bench"),
              "other_15": (independent, "raw"), "page_13": (mapped, "page")}

    arms = {}
    for name, params in (("legacy", legacy), ("selected", default)):
        paid = cv.PostParams(**asdict(params))
        with cv.served_constants(paid):
            rows = step_rows(head, step_videos, experiments, device)
        arms[name] = {
            "params": params.as_dict(),
            "steps_19_videos": summarize(rows),
            "steps_17_videos": summarize([row for row in rows if row["video"] not in DUPLICATE_HELDOUT]),
            "window_served": {scope: window_rows(probabilities, videos, kind, paid, steps_map)
                              for scope, (videos, kind) in scopes.items()},
            "window_raw": {scope: window_rows(probabilities, videos, kind,
                                              cv.PostParams(1, 0.0, 0.0, 0.0), steps_map)
                           for scope, (videos, kind) in scopes.items()},
        }

    common = sorted(set(arms["legacy"]["steps_19_videos"]["gaps"]) & set(arms["selected"]["steps_19_videos"]["gaps"]))
    gap_common = {arm: round(float(np.mean([arms[arm]["steps_19_videos"]["gaps"][v] for v in common])), 4)
                  for arm in ("legacy", "selected")}
    published = json.loads(CLAUDE_REPORT.read_text(encoding="utf-8"))["labels"]["original"]
    expected = {
        "steps_19_agree": published["v3_cv_post"]["steps_19_videos"]["agree"],
        "steps_17_agree": published["v3_cv_post"]["steps_17_videos"]["agree"],
        "steps_19_hit": published["v3_cv_post"]["steps_19_videos"]["hit"],
        "steps_19_false": published["v3_cv_post"]["steps_19_videos"]["false"],
        "steps_17_hit": published["v3_cv_post"]["steps_17_videos"]["hit"],
        "steps_17_false": published["v3_cv_post"]["steps_17_videos"]["false"],
    }
    actual = {
        "steps_19_agree": arms["selected"]["steps_19_videos"]["agree"],
        "steps_17_agree": arms["selected"]["steps_17_videos"]["agree"],
        "steps_19_hit": arms["selected"]["steps_19_videos"]["hit"],
        "steps_19_false": arms["selected"]["steps_19_videos"]["false"],
        "steps_17_hit": arms["selected"]["steps_17_videos"]["hit"],
        "steps_17_false": arms["selected"]["steps_17_videos"]["false"],
    }
    check = {key: {"reproduced": actual[key], "claude_reported": expected[key], "match": actual[key] == expected[key]}
             for key in expected}

    report = {
        "config": {"selected": default.as_dict(), "legacy": legacy.as_dict(),
                   "selection_json_sha256": json.loads((ROOT / "output/accuracy-bottleneck-20261102-claude/selection.json")
                                                       .read_text(encoding="utf-8"))["sha256"],
                   "served_module_constants": [served.SMOOTHING_WINDOWS, served.MINIMUM_CONFIDENCE,
                                               served.MINIMUM_SEGMENT_SECONDS]},
        "arms": arms,
        "score_gap_common_18_videos": gap_common,
        "reproduce_check": check,
        "all_match": all(item["match"] for item in check.values()),
    }
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# 默认后处理常数：改前 / 改后（默认跑一遍即新结果）", "",
             f"默认（= selection.json selected）：{default.as_dict()}",
             f"改前（= selection.json current）：{legacy.as_dict()}", "",
             "## 步骤口径", "",
             "| 口径 | 改前 | 改后（selected） | 差 |", "|---|---:|---:|---:|"]
    for key in ("steps_19_videos", "steps_17_videos"):
        a, b = arms["legacy"][key], arms["selected"][key]
        lines.append(f"| {key} 一致率 | {a['agree']}/{a['steps']} = {a['accuracy'] * 100:.2f}% | "
                     f"{b['agree']}/{b['steps']} = {b['accuracy'] * 100:.2f}% | {b['agree'] - a['agree']:+d} 步 |")
        lines.append(f"| {key} 漏检/误检 | {a['miss']}/{a['false']} | {b['miss']}/{b['false']} | "
                     f"漏检 {b['miss'] - a['miss']:+d}、误检 {b['false'] - a['false']:+d} |")
        lines.append(f"| {key} 单摆步骤 | {a['pendulum_agree']}/{a['pendulum_total']} | "
                     f"{b['pendulum_agree']}/{b['pendulum_total']} | {b['pendulum_agree'] - a['pendulum_agree']:+d} |")
        lines.append(f"| {key} 评分偏差 | {a['mean_score_gap']} | {b['mean_score_gap']} | "
                     f"{(b['mean_score_gap'] or 0) - (a['mean_score_gap'] or 0):+.2f} |")
    lines += ["", "## 窗口口径（服务端会平滑，默认平滑 5→1 会影响这组数）", "",
              "| 口径 | 改前 | 改后（selected） | 差 |", "|---|---:|---:|---:|"]
    for scope in scopes:
        a = arms["legacy"]["window_served"][scope]
        b = arms["selected"]["window_served"][scope]
        lines.append(f"| {scope}（平滑后） | {a['accuracy'] * 100:.2f}% | {b['accuracy'] * 100:.2f}% | "
                     f"{(b['accuracy'] - a['accuracy']) * 100:+.2f}pp |")
    lines += ["", "未平滑 argmax（后处理无关，用于与既有表格对齐）：", "",
              "| 口径 | 值 |", "|---|---:|"]
    for scope in scopes:
        lines.append(f"| {scope} | {arms['selected']['window_raw'][scope]['accuracy'] * 100:.2f}% |")
    lines += ["", "## 与 claude 报告复现比对", "",
              "| 项 | 本次（默认） | claude 报告 | 一致 |", "|---|---:|---:|---|"]
    for key, item in check.items():
        lines.append(f"| {key} | {item['reproduced']} | {item['claude_reported']} | {'是' if item['match'] else '否'} |")
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({"check": check, "all_match": report["all_match"]}, ensure_ascii=False, indent=1))
    for key in ("steps_19_videos", "steps_17_videos"):
        a, b = arms["legacy"][key], arms["selected"][key]
        print(key, f"{a['agree']}/{a['steps']} -> {b['agree']}/{b['steps']}",
              "miss/false", f"{a['miss']}/{a['false']} -> {b['miss']}/{b['false']}",
              "pendulum", f"{a['pendulum_agree']}/{a['pendulum_total']} -> {b['pendulum_agree']}/{b['pendulum_total']}",
              "gap", a["mean_score_gap"], "->", b["mean_score_gap"])
    for scope in scopes:
        a = arms["legacy"]["window_served"][scope]["accuracy"]
        b = arms["selected"]["window_served"][scope]["accuracy"]
        raw = arms["selected"]["window_raw"][scope]["accuracy"]
        print(f"window {scope}: served {a * 100:.2f}% -> {b * 100:.2f}% ; raw {raw * 100:.2f}%")


if __name__ == "__main__":
    main()
