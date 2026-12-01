"""第一次评测封存的 Tier-1 未见单摆视频，并用同一口径给出已知留出参照。

真值给两列：
- official：`ml/train_pendulum_action_model.py:read_segments`（step_label + STEP_TO_LABEL），
  与现有单摆基准、v3 训练同一条路径，可直接与官方 45.19% 口径对照；
- keywords：我自己的关键字映射，仅作敏感性检查（两列差异说明映射本身的影响）。

统一口径：0.5 秒切窗、6 类掩码、无拒识；另给叠加 OOF 先验偏置（alpha=0.4）一列。
只读标注；特征缓存写自己的目录；不训练、不改他人文件、不动线上。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import hand_reliability_gate as gate
import predict_universal_video as served
import train_universal_semantic_model as semantic
from improve_pendulum_action_model import rgb_features as extract_rgb
from lab_operation_image_probe import load_backbone
from train_pendulum_action_model import LABELS, DatasetSpec, read_segments
from train_temporal_segmentation import window_head_probabilities

DATA = ROOT / "datasets/simple-pendulum"
CACHE = ROOT / "output/accuracy-caliber-dsh-20261102/tier1-unseen/features"
BACKBONE = ROOT / "output/real-lab-training-20261026/run-v1/backbone.safetensors"

GROUPS = {
    "tier1_unseen": ["BV1cE411p74f-online-validation", "BV1nq4y1U7VZ-online-review", "BV1BP4y1Z7Lt-online-train"],
    "same_author_control": ["BV1Na4y1i7MT-online-review"],
    "heldout_reference": ["BV1Bx4y1r7dk-independent", "BV1xp421S7U5-independent",
                          "BV1e8411P7Tf-independent-round5", "BV1No4y1x7Sj-independent-round7"],
}
RISK_NOTES = {"BV1BP4y1Z7Lt-online-train": "目录名带 -online-train，可能被更早的 online 流程用过，不算零重叠"}

KEYWORDS = [
    ("测量摆球直径", ("直径", "卡尺")),
    ("测量摆长", ("摆长", "摆线长度", "刻度尺")),
    ("释放并开始计时", ("释放", "松开")),
    ("记录数据", ("记录", "数据", "表格")),
    ("观察并累计计时", ("观察", "摆动", "计时", "累计", "秒表", "读数", "周期")),
    ("静止/准备", ("准备", "搭建", "摆放", "调整", "检查", "校准", "固定", "介绍", "整理")),
]


def keyword_label(text: str) -> int:
    for label, words in KEYWORDS:
        if any(word in text for word in words):
            return LABELS.index(label)
    return -1


def truth_arrays(times: np.ndarray, csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    official = np.full(len(times), -1, dtype=int)
    for segment in read_segments(csv_path):
        official[(times >= segment.start_s) & (times < segment.end_s)] = segment.label_index
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: float(row["start_s"]))
    keywords = np.full(len(times), -1, dtype=int)
    for row in rows:
        label = keyword_label(row["step_label"].strip())
        if label < 0:
            label = keyword_label(row["action_label"].strip())
        if label >= 0:
            keywords[(times >= float(row["start_s"])) & (times < float(row["end_s"]))] = label
    return official, keywords


def metrics(labels: np.ndarray, probabilities6: np.ndarray) -> dict:
    keep = labels >= 0
    y, p = labels[keep], probabilities6[keep]
    if not len(y):
        return {"windows": 0}
    pred = p.argmax(1)
    per_class = {}
    for index, name in enumerate(LABELS):
        mask = y == index
        if mask.any():
            per_class[name] = {"windows": int(mask.sum()), "recall": round(float((pred[mask] == index).mean()), 4)}
    return {"windows": len(y), "accuracy": round(float((pred == y).mean()), 4),
            "macro_recall": round(float(np.mean([(pred[y == c] == c).mean() for c in sorted(set(y.tolist()))])), 4),
            "per_class": per_class, "unlabelled_windows": int((~keep).sum())}


def with_prior_bias(probabilities6: np.ndarray, bias: np.ndarray, alpha: float) -> np.ndarray:
    logits = np.log(np.maximum(probabilities6, 1e-12)) + alpha * bias
    logits -= logits.max(1, keepdims=True)
    out = np.exp(logits)
    return out / out.sum(1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102/tier1-unseen")
    parser.add_argument("--bias-alpha", type=float, default=0.4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    semantic.rgb_features = gate.cached_rgb
    _, tests = semantic.pendulum_videos(None, torch.device("cpu"))
    rgb_by_id = {video["id"]: np.asarray(video["rgb"], dtype=np.float32) for video in tests}

    backbone = load_backbone(BACKBONE, device)
    head, _ = served.load_members(served.MODEL_DIR, device)
    bias_path = ROOT / "output/accuracy-tuning-20261102-antigravity/model-improvement/improvement_results.json"
    bias = np.asarray(json.loads(bias_path.read_text(encoding="utf-8"))
                      ["bias_configuration"]["raw_ce_bias"], dtype=float)
    pendulum_columns = [semantic.ACTIONS.index(value) for value in semantic.PENDULUM_TO_ACTION.values()]

    results = {}
    for group, names in GROUPS.items():
        results[group] = {}
        for name in names:
            directory = DATA / name
            if name in rgb_by_id:
                rgb = rgb_by_id[name]
            else:
                spec = DatasetSpec(dataset_id=name, dataset_dir=directory, media_dir=directory,
                                   frames_dir=directory / "frames_5fps",
                                   segments_csv=directory / "action_segments.csv")
                rgb = extract_rgb(spec, CACHE, backbone, device)
            times = served.window_times(len(rgb))
            probabilities = window_head_probabilities(head, {"rgb": rgb, "times": times}, device)
            six = probabilities[:, pendulum_columns]
            official, keywords = truth_arrays(times, directory / "action_segments.csv")
            entry = {"frames": len(rgb), "windows": len(times),
                     "segments": len(read_segments(directory / "action_segments.csv")),
                     "risk": RISK_NOTES.get(name),
                     "official": metrics(official, six),
                     "keywords": metrics(keywords, six),
                     "official_with_prior_bias": metrics(official, with_prior_bias(six, bias, args.bias_alpha))}
            results[group][name] = entry
            print(f"{group:20s} {name:34s} frames={entry['frames']:5d} windows={entry['windows']:5d} "
                  f"official={entry['official']['accuracy'] * 100:.2f}% "
                  f"keyword={entry['keywords']['accuracy'] * 100:.2f}% "
                  f"bias={entry['official_with_prior_bias']['accuracy'] * 100:.2f}%", flush=True)

    payload = {"mapping": {"official": "train_pendulum_action_model.read_segments (step_label + STEP_TO_LABEL)",
                           "keywords": {label: list(words) for label, words in KEYWORDS}},
               "groups": results, "bias_alpha": args.bias_alpha,
               "notes": {"protocol": "0.5 秒切窗、6 类掩码、无拒识；official 列可与官方 45.19% 口径对照",
                         "tier1_risk": "BV1BP4y1Z7Lt 目录名带 -online-train，单独标注"}}
    (args.output / "tier1-eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float),
                                                encoding="utf-8")

    lines = ["# Tier-1 未见单摆视频：首次评测（dsh）", "",
             "口径：0.5 秒切窗、6 类掩码、无拒识。official 真值 = `read_segments`（与 v3 训练同路径，可与 45.19% 对照）；"
             "keyword 真值 = 我的关键字映射，仅作敏感性检查。", "",
             "| 组 | 视频 | 帧 | 窗 | 段 | official top-1 | 宏召回 | keyword top-1 | +先验偏置 | 备注 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for group, videos in results.items():
        for name, item in videos.items():
            lines.append(f"| {group} | {name} | {item['frames']} | {item['windows']} | {item['segments']} | "
                         f"{item['official']['accuracy'] * 100:.2f}% | {item['official']['macro_recall'] * 100:.2f}% | "
                         f"{item['keywords']['accuracy'] * 100:.2f}% | "
                         f"{item['official_with_prior_bias']['accuracy'] * 100:.2f}% | {item['risk'] or ''} |")
    lines += ["", "## 逐类召回（official 真值、无偏置）", "",
              "| 视频 | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for group, videos in results.items():
        for name, item in videos.items():
            cells = [f"{item['official']['per_class'][label]['recall']:.2f}"
                     if label in item["official"]["per_class"] else "-" for label in LABELS]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (args.output / "tier1-eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", args.output / "tier1-eval.md")


if __name__ == "__main__":
    main()
