"""第 24 步：盘点 96 段基准之外、可用于「未见数据」验证的素材，并给出可用性判定。

判定维度：是否有 5FPS 帧 + action_segments.csv 标签、标签是否教师确认、是否在训练 manifest 中、
是否与 ZCode 标记的同源重复簇重合、是否已被本轮盲测/报告用过。

只读；产物 output/unseen_readiness_dsh_20261103/。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/unseen_readiness_dsh_20261103"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
DUPS = ROOT / "output/data-quality-20261102-zcode/duplicate-video-pairs.csv"
MANIFESTS = sorted((ROOT / "ml/benchmarks").glob("simple-pendulum-model1-training-*.json"))
TIER1_MANIFEST = ROOT / "output/unseen-video-audit-20261102-antigravity/FROZEN_UNSEEN_EVAL_MANIFEST.csv"
USED_BY = {
    "BV1cE411p74f-online-validation": "第16步 Tier-1 首评（我）+ claude 第16步盲测",
    "BV1nq4y1U7VZ-online-review": "第16步 Tier-1 首评（我）+ claude 第16步盲测",
    "BV1BP4y1Z7Lt-online-train": "第16步 Tier-1 首评（我）+ claude 第16步盲测（另被边界模型用过）",
    "BV1Na4y1i7MT-online-review": "第16步同作者对照（我）",
}


def bv_id(name: str) -> str:
    return name.split("-")[0]


def manifest_videos() -> set[str]:
    names = set()
    for path in MANIFESTS:
        text = path.read_text(encoding="utf-8")
        for token in text.replace('"', " ").replace(",", " ").split():
            if token.startswith("BV"):
                names.add(token)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    split = {row["video_id"]: row["split"] for row in csv.DictReader(SPLIT.open(encoding="utf-8-sig"))}
    manifest_videos()
    manifest_text = "\n".join(path.read_text(encoding="utf-8") for path in MANIFESTS)
    dup_pairs = list(csv.DictReader(DUPS.open(encoding="utf-8-sig")))
    dup_sources = {}
    for row in dup_pairs:
        if row["cross_split"] == "True":
            dup_sources.setdefault(row["video_a"], []).append(row["video_b"])
            dup_sources.setdefault(row["video_b"], []).append(row["video_a"])

    candidates = []
    for seg in sorted((ROOT / "datasets").rglob("action_segments.csv")):
        directory = seg.parent
        if directory.name in split:
            continue
        try:
            segments = list(csv.DictReader(seg.open(encoding="utf-8-sig", errors="replace")))
        except (OSError, UnicodeDecodeError, ValueError):
            segments = []
        frames = (directory / "frames_5fps").is_dir()
        candidates.append({
            "video_id": directory.name,
            "dataset_dir": str(directory.relative_to(ROOT)).replace("\\", "/"),
            "segments": len(segments),
            "frames_5fps": frames,
            "teacher_confirmed": False,
            "in_training_manifest": bv_id(directory.name) in manifest_text,
            "duplicate_of": dup_sources.get(directory.name, [])
            + [f"{other}（同 BV 前缀）" for other in dup_sources
               if bv_id(other) == bv_id(directory.name) and other != directory.name],
            "used_by": USED_BY.get(directory.name, ""),
        })

    for item in candidates:
        reasons = []
        if not item["teacher_confirmed"]:
            reasons.append("标签为 AI 初标，无教师确认")
        if item["in_training_manifest"]:
            reasons.append("已进入训练 manifest")
        if item["duplicate_of"]:
            reasons.append(f"与 {item['duplicate_of']} 同源/重复")
        if item["used_by"]:
            reasons.append("已被本轮盲测/报告使用")
        if not item["frames_5fps"]:
            reasons.append("缺少 5FPS 帧")
        item["unusable_reasons"] = reasons
        item["verdict"] = "不可用作未见验证" if reasons else "候选可用（需进一步核对）"

    tier3 = []
    if TIER1_MANIFEST.exists():
        for row in csv.DictReader(TIER1_MANIFEST.open(encoding="utf-8-sig")):
            if row["tier"].startswith("Tier_3"):
                tier3.append({"video_id": row["bvid"], "experiment": row["experiment"],
                              "frames": int(row["frame_count"]), "fps": float(row["fps"]),
                              "segments": int(row["action_segments_count"]),
                              "labels": "待教师标注（PENDING_TEACHER_LABELS）"})

    ibm = {
        "path": "datasets/external/ibm-lab-actions-14235875",
        "content": "Zenodo 14235875，MeasureSolid / Stir 单动作 4 秒片段（4 fps、16 帧）",
        "labelled": True,
        "how_many": "本地 75 段（51 训练 / 12 验证 / 12 测试）",
        "why_not_used": "4fps 单动作碎片、与 5fps 连续流程口径不同；已被本项目 pilot 抽过特征；"
                        "只能做两类单动作探针，不能当全流程未见基准",
    }

    payload = {"split": {"train": sum(1 for v in split.values() if v == "train"),
                         "heldout": sum(1 for v in split.values() if v == "heldout")},
               "outside_split_labelled": candidates,
               "tier3_unlabelled_reserves": tier3,
               "external_ibm": ibm,
               "usable_count": sum(1 for item in candidates if item["verdict"].startswith("候选可用")),
               "conclusion": "96 段基准之外没有可用的干净未见标注数据",
               "tier1_reference": {"v3": 0.2694, "blend_0.58": 0.2876, "delta_pp": 1.82,
                                   "windows": 824, "videos": 3,
                                   "note": "Tier-1 已于第16步被使用，严格说不再是盲测"}}
    (args.output / "inventory.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# 未见数据可用性盘点（第 24 步）", "",
             f"基准划分：{payload['split']['train']} 训练 / {payload['split']['heldout']} 留出。",
             "", "## 1. 96 段之外的带标注目录", "",
             "| 目录 | 段数 | 5FPS | 训练 manifest | 同源重复 | 已被使用 | 判定 |",
             "|---|---:|---|---|---|---|---|"]
    for item in candidates:
        lines.append(f"| {item['video_id']} | {item['segments']} | {'是' if item['frames_5fps'] else '否'} | "
                     f"{'是' if item['in_training_manifest'] else '否'} | "
                     f"{','.join(item['duplicate_of']) or '—'} | {item['used_by'] or '—'} | {item['verdict']} |")
    lines += ["", "## 2. 未标注储备（Tier-3）", "", "| 视频 | 实验 | 帧 | fps | 段 | 标签 |", "|---|---|---:|---:|---:|---|"]
    for item in tier3:
        lines.append(f"| {item['video_id']} | {item['experiment']} | {item['frames']} | {item['fps']} | "
                     f"{item['segments']} | {item['labels']} |")
    lines += ["", "## 3. 外部数据集（IBM）", "",
              f"- 路径：`{ibm['path']}`；{ibm['content']}；{ibm['how_many']}。",
              f"- 不作为全流程未见基准的原因：{ibm['why_not_used']}。", ""]
    conclusion = "- 可用作「干净未见全流程验证」的标注数据：**{} 段**。".format(payload["usable_count"])
    conclusion += "\n- 现有 Tier-1（3 段 / 824 窗）已在第 16 步被使用，严格意义上不再是盲测；" \
                  "它给出的 v3 26.94% → 0.58 融合 28.76%（+1.82pp）是本轮唯一的未见来源对比。"
    conclusion += "\n- 3 个聚类的符号翻转置换最小双侧 p = 2/2³ = 0.25，无论效应多大都不可能在 5% 水平显著；" \
                  "按第 10 步的功效换算，要在 1.8pp 量级上取得 80% 把握约需 40–70 段独立视频。"
    lines += ["", "## 4. 结论", "", conclusion]
    (args.output / "INVENTORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"outside_split": len(candidates), "usable": payload["usable_count"],
                      "tier3": len(tier3)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
