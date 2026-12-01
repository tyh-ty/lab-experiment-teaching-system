"""量化默认后处理切换（smoothing 1 / conf 0.4 / min_seg 1.0）的收益与代价。

服务端口径：视频按 0.5 秒步长切窗（predict_universal_video.window_times），与线上一致。
只读缓存概率与标注；不训练、不重跑模型、不改他人文件。

输出（output/accuracy-caliber-dsh-20261102/default-switch-decision/）：
- report.json：三个常数组合的逐步明细、受影响视频清单、真实上传视频结果
- report.md：改前/改后对照表与决策依据

三个组合：
- legacy：smoothing 5 / conf 0.5 / min_seg 2.0（改前默认）
- new   ：smoothing 1 / conf 0.4 / min_seg 1.0（当前默认，selection.json selected）
- middle：smoothing 5 / conf 0.4 / min_seg 1.0（预先声明的"分场景"候选，只评一次）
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
import predict_universal_video as served
import train_universal_semantic_model as semantic
from experiment_evaluation import (
    MIN_EVIDENCE_SECONDS,
    build_protocol,
    evaluate_experiment,
)
from postprocess_defaults import default_params, legacy_params
from train_temporal_segmentation import (
    SUSPECT_SOURCES,
    allowed_for,
    window_head_probabilities,
)

CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"
REVIEW = ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json"
REAL_FEATURES = ROOT / "output/dinov2-20261102/real-video-features"
DUPLICATE_HELDOUT = {"BV16Q7wzTEHB-independent", "BV13HmhBxELP-independent"}
WINDOWS_PER_SECOND = 10
ACTIONS = semantic.ACTIONS


def truth_present(video: dict, labels: list[str]) -> bool:
    indices = [ACTIONS.index(label) for label in labels]
    return float(np.isin(video["labels"], indices).sum()) / WINDOWS_PER_SECOND >= MIN_EVIDENCE_SECONDS


def evaluate_arm(videos: list[dict], experiments: dict, probabilities: dict, times: dict, params) -> list[dict]:
    """按给定常数把每个视频的窗口概率变成逐步判定，附带证据秒数与出现时刻。"""
    paid = cv.PostParams(**asdict(params))
    rows = []
    protocol_cache = {}
    with cv.served_constants(paid):
        for video in videos:
            experiment = experiments[video["id"]]
            protocol = protocol_cache.setdefault(experiment, build_protocol(experiment))
            allowed = sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})
            observations = served.recognize(probabilities[video["id"]], times[video["id"]], ACTIONS, allowed)
            evaluation = evaluate_experiment(protocol, observations, {"name": "universal"})
            steps = []
            for step in evaluation["steps"]:
                if not step["acceptedLabels"]:
                    continue
                evidence = [item for item in observations if item["label"] in step["acceptedLabels"]]
                seconds = sum(item["end"] - item["start"] for item in evidence)
                steps.append({"step": step["name"], "truth": truth_present(video, step["acceptedLabels"]),
                              "detected": bool(step["score"]),
                              "evidence_seconds": round(float(seconds), 2),
                              "evidence_start": round(float(evidence[0]["start"]), 2) if evidence else None,
                              "max_score": step["maxScore"], "score": step["score"]})
            rows.append({"video": video["id"], "experiment": experiment, "steps": steps,
                         "auto_score": evaluation["overallScore"],
                         "label_score": round(sum(s["max_score"] for s in steps if s["truth"]) /
                                              max(sum(s["max_score"] for s in steps), 1) * 100)})
    return rows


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
            "recall": round(hit / max(hit + miss, 1), 4), "specificity": round(reject / max(false + reject, 1), 4),
            "balanced_accuracy": round(0.5 * (hit / max(hit + miss, 1) + reject / max(false + reject, 1)), 4),
            "pendulum_agree": sum(1 for _, _, s in pendulum if s["truth"] == s["detected"]),
            "pendulum_total": len(pendulum),
            "pendulum_hit": sum(1 for _, _, s in pendulum if s["truth"] and s["detected"]),
            "pendulum_miss": sum(1 for _, _, s in pendulum if s["truth"] and not s["detected"]),
            "pendulum_false": sum(1 for _, _, s in pendulum if not s["truth"] and s["detected"]),
            "scored": len(scored), "mean_score_gap": round(float(np.mean(gaps)), 2) if gaps else None,
            "gaps": {row["video"]: abs(row["auto_score"] - row["label_score"]) for row in scored}}


def diff_steps(before: list[dict], after: list[dict]) -> dict:
    """列出两个组合之间发生翻转的步骤（名称、视频、证据秒数）。"""
    index = {row["video"]: {s["step"]: s for s in row["steps"]} for row in before}
    gains, losses = [], []
    for row in after:
        for step in row["steps"]:
            old = index[row["video"]][step["step"]]
            if bool(old["detected"]) == bool(step["detected"]):
                continue
            item = {"video": row["video"], "experiment": row["experiment"], "step": step["step"],
                    "truth": step["truth"],
                    "evidence_seconds_before": old["evidence_seconds"], "evidence_seconds_after": step["evidence_seconds"],
                    "evidence_start_after": step["evidence_start"]}
            if step["truth"] and step["detected"]:
                gains.append(item)
            elif (not step["truth"]) and step["detected"] or step["truth"] and not step["detected"]:
                losses.append(item)
            else:
                gains.append(item)
    return {"recovered_misses": [g for g in gains if g["truth"]],
            "new_false_alarms": [g for g in losses if not g["truth"]],
            "other_flips": [g for g in gains + losses if not (g["truth"] and g.get("evidence_seconds_after"))]}


def upload_arm(probabilities: np.ndarray, times: np.ndarray, params) -> dict:
    protocol = build_protocol("mechanics")
    allowed = sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})
    paid = cv.PostParams(**asdict(params))
    with cv.served_constants(paid):
        observations = served.recognize(probabilities, times, ACTIONS, allowed)
    evaluation = evaluate_experiment(protocol, observations, {"name": "universal"})
    detected = [step["name"] for step in evaluation["steps"] if step.get("score")]
    return {"score": evaluation["overallScore"], "detected_steps": detected,
            "observations": [(o["label"], o["start"], o["end"]) for o in observations]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output/accuracy-caliber-dsh-20261102/default-switch-decision")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    semantic.rgb_features = gate.cached_rgb

    _, annotated = semantic.annotated_videos(None, device)
    _, pendulum = semantic.pendulum_videos(None, device)
    steps_map = audit.steps.EXPERIMENT_BY_VIDEO
    experiments = {v["id"]: "mechanics" for v in pendulum}
    experiments.update({v["id"]: steps_map[v["id"]] for v in annotated if v["id"] in steps_map})
    videos = [v for v in annotated if v["id"] in steps_map] + list(pendulum)

    head, _ = served.load_members(served.MODEL_DIR, device)
    probabilities, times = {}, {}
    for video in videos:
        times[video["id"]] = served.window_times(len(video["rgb"]))
        probabilities[video["id"]] = window_head_probabilities(
            head, {"rgb": video["rgb"], "times": times[video["id"]]}, device)

    arms = {
        "legacy": legacy_params(),
        "new": default_params(),
        "middle": type(default_params())(
            smoothing_windows=5, background_bias=0.0, minimum_confidence=0.4, minimum_segment_seconds=1.0),
    }
    results = {name: evaluate_arm(videos, experiments, probabilities, times, params) for name, params in arms.items()}
    dedup = [v for v in videos if v["id"] not in DUPLICATE_HELDOUT]
    summaries = {name: {"steps_19": summarize(rows),
                        "steps_17": summarize([row for row in rows if row["video"] not in DUPLICATE_HELDOUT])}
                 for name, rows in results.items()}
    dedup_names = {v["id"] for v in dedup}
    _ = dedup_names

    flips = {"new_vs_legacy": diff_steps(results["legacy"], results["new"]),
             "middle_vs_legacy": diff_steps(results["legacy"], results["middle"])}

    per_video = {}
    legacy_index = {row["video"]: row for row in results["legacy"]}
    for row in results["new"]:
        old = legacy_index[row["video"]]
        per_video[row["video"]] = {"experiment": row["experiment"],
                                   "agree_before": sum(1 for s in old["steps"] if s["truth"] == s["detected"]),
                                   "agree_after": sum(1 for s in row["steps"] if s["truth"] == s["detected"]),
                                   "false_before": sum(1 for s in old["steps"] if not s["truth"] and s["detected"]),
                                   "false_after": sum(1 for s in row["steps"] if not s["truth"] and s["detected"]),
                                   "miss_before": sum(1 for s in old["steps"] if s["truth"] and not s["detected"]),
                                   "miss_after": sum(1 for s in row["steps"] if s["truth"] and not s["detected"]),
                                   "score_gap_after": row["auto_score"] - row["label_score"]
                                   if row["auto_score"] is not None else None}
    hurt = sorted([{"video": v, **{k: d[k] for k in ("experiment", "false_before", "false_after",
                                                    "miss_before", "miss_after", "agree_before", "agree_after")}}
                   for v, d in per_video.items()
                   if d["false_after"] > d["false_before"] or d["agree_after"] < d["agree_before"]],
                  key=lambda item: (item["agree_after"] - item["agree_before"], item["false_after"] - item["false_before"]))
    helped = sorted([{"video": v, **{k: d[k] for k in ("experiment", "false_before", "false_after",
                                                      "miss_before", "miss_after", "agree_before", "agree_after")}}
                     for v, d in per_video.items() if d["agree_after"] > d["agree_before"]],
                    key=lambda item: -(item["agree_after"] - item["agree_before"]))

    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    real_id = review["video"]["id"]
    with np.load(REAL_FEATURES / f"{real_id}.npz", allow_pickle=False) as data:
        real_times = served.window_times(len(data["global"]))
    with np.load(CACHE, allow_pickle=False) as cache:
        real_probabilities = cache["upload_v3"].astype(np.float64)
        window_probabilities = {v["id"]: cache[f"test_{v['id']}_v3"].astype(np.float64) for v in annotated + pendulum}
    assert real_probabilities.shape[0] == len(real_times), (real_probabilities.shape, len(real_times))
    uploads = {name: upload_arm(real_probabilities, real_times, params) for name, params in arms.items()}

    segments = [{"label": item["label_id"], "start": float(item["start_s"]), "end": float(item["end_s"])}
                for item in review["segments"]]
    for name, item in uploads.items():
        detail = []
        for label, start, end in item["observations"]:
            best, overlap = None, 0.0
            for seg in segments:
                span = max(0.0, min(end, seg["end"]) - max(start, seg["start"]))
                if span > overlap:
                    best, overlap = seg, span
            detail.append({"label": label, "start": start, "end": end,
                           "seconds": round(end - start, 2),
                           "reviewed_label": best["label"] if best else None,
                           "overlap_seconds": round(overlap, 2),
                           "inside_reviewed": overlap > 0,
                           "label_matches_review": bool(best and best["label"] == label and overlap > 0)})
        item["observation_review"] = detail
        item["correct_seconds_inside_review"] = round(sum(d["overlap_seconds"] for d in detail
                                                          if d["label_matches_review"]), 2)
        item["review_automatic_scoring_allowed"] = review.get("automatic_scoring_allowed")

    # 服务端窗口口径：只有平滑跨度影响，门限/最短段不影响
    def window_scopes(params) -> dict:
        paid = cv.PostParams(**asdict(params))
        independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
        mapped = [v for v in independent if v["id"] in steps_map]
        clean = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
        scopes = {"pendulum_6": (pendulum, "bench"), "pendulum_4": (clean, "bench"),
                  "other_15": (independent, "raw"), "page_13": (mapped, "page")}
        out = {}
        for scope, (group, kind) in scopes.items():
            truths, predictions = [], []
            for video in group:
                p = window_probabilities[video["id"]].copy()
                if kind == "bench":
                    p = audit.bench_mask(p)
                    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
                elif kind == "page":
                    p = served.restrict(p, ACTIONS, allowed_for(steps_map[video["id"]]))
                p = cv.smooth_windows(p, cv.windows_for_stride(paid.smoothing_windows, cv.stride_of(video["times"])))
                truths.append(video["labels"])
                predictions.append(p.argmax(1))
            y = np.concatenate(truths)
            pred = np.concatenate(predictions)
            out[scope] = {"windows": len(y), "accuracy": round(float((pred == y).mean()), 4)}
        return out

    windows = {name: window_scopes(params) for name, params in arms.items()}

    payload = {
        "arms": {name: params.as_dict() for name, params in arms.items()},
        "summaries": summaries,
        "per_video": per_video,
        "hurt_videos": hurt,
        "helped_videos": helped,
        "flips": flips,
        "upload": uploads,
        "window_served": windows,
        "notes": {
            "middle_arm": "预先声明的分场景候选（平滑保留 5），对同一 78 步的第二次查看，只作决策参考，不作新选参",
            "windows": "窗口口径只有平滑跨度影响，门限/最短段不影响；未平滑 argmax 与后处理无关",
        },
    }
    (args.output / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float),
                                             encoding="utf-8")

    lines = ["# 默认后处理切换：收益与代价量化（服务端口径）", "",
             f"- legacy（改前）：{arms['legacy'].as_dict()}",
             f"- new（当前默认）：{arms['new'].as_dict()}",
             f"- middle（分场景候选，只评一次）：{arms['middle'].as_dict()}", "",
             "## 0. 服务端窗口口径（只有平滑跨度影响）", "",
             "| 口径 | legacy（平滑5） | new（平滑1） | middle（平滑5） |", "|---|---:|---:|---:|"]
    for scope in ("pendulum_6", "pendulum_4", "other_15", "page_13"):
        lines.append(f"| {scope} | {windows['legacy'][scope]['accuracy'] * 100:.2f}% | "
                     f"{windows['new'][scope]['accuracy'] * 100:.2f}% | "
                     f"{windows['middle'][scope]['accuracy'] * 100:.2f}% |")
    lines += ["", "## 1. 步骤级改前/改后", "",
              "| 口径 | legacy | new | middle |", "|---|---:|---:|---:|"]
    for scope in ("steps_19", "steps_17"):
        for name in ("legacy", "new", "middle"):
            item = summaries[name][scope]
            if name == "legacy":
                lines.append(f"| {scope} 一致率 | {item['agree']}/{item['steps']} = {item['accuracy'] * 100:.2f}% | "
                             f"{summaries['new'][scope]['agree']}/{item['steps']} = "
                             f"{summaries['new'][scope]['accuracy'] * 100:.2f}% | "
                             f"{summaries['middle'][scope]['agree']}/{item['steps']} = "
                             f"{summaries['middle'][scope]['accuracy'] * 100:.2f}% |")
        lines.append(f"| {scope} 命中/漏检/误检 | {summaries['legacy'][scope]['hit']} / "
                     f"{summaries['legacy'][scope]['miss']} / {summaries['legacy'][scope]['false']} | "
                     f"{summaries['new'][scope]['hit']} / {summaries['new'][scope]['miss']} / "
                     f"{summaries['new'][scope]['false']} | {summaries['middle'][scope]['hit']} / "
                     f"{summaries['middle'][scope]['miss']} / {summaries['middle'][scope]['false']} |")
        lines.append(f"| {scope} 单摆步骤 | {summaries['legacy'][scope]['pendulum_agree']}/"
                     f"{summaries['legacy'][scope]['pendulum_total']} | {summaries['new'][scope]['pendulum_agree']}/"
                     f"{summaries['new'][scope]['pendulum_total']} | {summaries['middle'][scope]['pendulum_agree']}/"
                     f"{summaries['middle'][scope]['pendulum_total']} |")
        lines.append(f"| {scope} 平衡准确率 | {summaries['legacy'][scope]['balanced_accuracy'] * 100:.2f}% | "
                     f"{summaries['new'][scope]['balanced_accuracy'] * 100:.2f}% | "
                     f"{summaries['middle'][scope]['balanced_accuracy'] * 100:.2f}% |")
        lines.append(f"| {scope} 评分偏差 | {summaries['legacy'][scope]['mean_score_gap']} | "
                     f"{summaries['new'][scope]['mean_score_gap']} | {summaries['middle'][scope]['mean_score_gap']} |")
    flips_head = (f"- 找回漏检 {len(flips['new_vs_legacy']['recovered_misses'])} 个、新增误检 "
                  f"{len(flips['new_vs_legacy']['new_false_alarms'])} 个")
    lines += ["", "## 2. new 相对 legacy 的翻转明细", "", flips_head, "",
              "| 视频 | 实验 | 步骤 | 真值 | 改前证据秒 | 改后证据秒 |", "|---|---|---|---:|---:|---:|"]
    for item in flips["new_vs_legacy"]["recovered_misses"]:
        lines.append(f"| {item['video']} | {item['experiment']} | {item['step']} | 应做 | "
                     f"{item['evidence_seconds_before']} | {item['evidence_seconds_after']} |")
    lines += ["", "| 视频 | 实验 | 步骤 | 真值 | 改前证据秒 | 改后证据秒 | 改后证据起点 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for item in flips["new_vs_legacy"]["new_false_alarms"]:
        lines.append(f"| {item['video']} | {item['experiment']} | {item['step']} | 不应做 | "
                     f"{item['evidence_seconds_before']} | {item['evidence_seconds_after']} | "
                     f"{item['evidence_start_after']} |")
    lines += ["", "## 3. 受影响视频", "", "净改善："]
    for item in helped:
        lines.append(f"- {item['video']}（{item['experiment']}）一致 {item['agree_before']}→{item['agree_after']}，"
                     f"漏检 {item['miss_before']}→{item['miss_after']}，误检 {item['false_before']}→{item['false_after']}")
    lines.append("")
    lines.append("变差：")
    for item in hurt:
        lines.append(f"- {item['video']}（{item['experiment']}）一致 {item['agree_before']}→{item['agree_after']}，"
                     f"漏检 {item['miss_before']}→{item['miss_after']}，误检 {item['false_before']}→{item['false_after']}")
    lines += ["", "## 4. 真实上传视频（已知来源，非留出集）", "",
              "| 常数 | 自动分数 | 检出步骤数 | 证据 |", "|---|---:|---:|---|"]
    for name in ("legacy", "new", "middle"):
        item = uploads[name]
        lines.append(f"| {name} | {item['score']} | {len(item['detected_steps'])} | "
                     f"{'; '.join(item['detected_steps']) or '无'} |")
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({name: {scope: {k: v for k, v in summaries[name][scope].items()
                                    if k in ("agree", "steps", "hit", "miss", "false", "accuracy",
                                             "balanced_accuracy", "pendulum_agree", "mean_score_gap")}
                              for scope in ("steps_19", "steps_17")} for name in arms},
                     ensure_ascii=False, indent=1))
    print("flips new vs legacy: recovered", len(flips["new_vs_legacy"]["recovered_misses"]),
          "new_false", len(flips["new_vs_legacy"]["new_false_alarms"]))
    print("flips middle vs legacy: recovered", len(flips["middle_vs_legacy"]["recovered_misses"]),
          "new_false", len(flips["middle_vs_legacy"]["new_false_alarms"]))
    print("upload", {name: (uploads[name]["score"], uploads[name]["detected_steps"]) for name in arms})


if __name__ == "__main__":
    main()
