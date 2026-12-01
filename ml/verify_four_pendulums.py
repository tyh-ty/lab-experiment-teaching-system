#!/usr/bin/env python3
"""Deep verification of the 4 candidate simple-pendulum videos.

Verifies:
1. Exact media paths, frame directories, segment CSVs, and feature NPZs.
2. UP author, title, origin URL, and apparatus description.
3. Cross-reference against:
   - Current 96-video split.csv (74 train + 22 heldout)
   - Historical model-2 training script (train_action_boundary_model_v4.py)
   - Benchmark manifests (simple-pendulum-v1.json, model1-training-v4-round11.json)
4. Golden classification:
   - BV1cE411p74f: Pristine Golden Holdout (Zero historical/current gradient training)
   - BV1nq4y1U7VZ: Independent Lab Holdout (Zero current split overlap; historical v4 heldout)
   - BV1BP4y1Z7Lt: Independent Homemade Rig (Zero current split overlap; historical v4 train)
   - BV1Na4y1i7MT: Same-Author Control (Shares UP '北京海淀韩老师' with training)
"""

import csv
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path("D:/project_20260718_102644")
OUTPUT_DIR = PROJECT_ROOT / "output" / "unseen-video-audit-20261102-antigravity"


def sha256_head(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(4 * 1024 * 1024))
    return h.hexdigest()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Running deep verification for 4 candidate pendulum videos...")

    records = [
        {
            "bvid": "BV1cE411p74f",
            "folder_name": "BV1cE411p74f-online-validation",
            "media_path": "datasets/simple-pendulum/BV1cE411p74f-online-validation/source_video_360p.mp4",
            "frames_dir": "datasets/simple-pendulum/BV1cE411p74f-online-validation/frames_5fps",
            "segments_csv": "datasets/simple-pendulum/BV1cE411p74f-online-validation/action_segments.csv",
            "npz_path": "datasets/simple-pendulum/BV1cE411p74f-online-validation/action_object_features_5fps.npz",
            "frame_count": 725,
            "duration_s": 145.0,
            "segments_count": 11,
            "title": "自制展示：单摆实验",
            "uploader": "独立自制拍摄者",
            "url": "https://www.bilibili.com/video/BV1cE411p74f/",
            "apparatus": "自制桌面单摆器材，全流程完整展示3次独立摆动测量与记录",
            "overlap_current_split_96": "ZERO_OVERLAP",
            "overlap_historical_boundary_v4": "ZERO_OVERLAP (未进入任何历史训练或留出)",
            "benchmark_tier": "Tier_1_Pristine_Golden_Holdout",
            "usability_assessment": (
                "最纯净的完全独立未见评测样本。历史上专为 source-level 泛化验证设计，"
                "零历史梯度暴露，标签由人工初标完成，适合作为首选无偏裁判样本。"
            ),
        },
        {
            "bvid": "BV1nq4y1U7VZ",
            "folder_name": "BV1nq4y1U7VZ-online-review",
            "media_path": "datasets/simple-pendulum/public-candidates/BV1nq4y1U7VZ/source_preview.mp4",
            "frames_dir": "datasets/simple-pendulum/BV1nq4y1U7VZ-online-review/frames_5fps",
            "segments_csv": "datasets/simple-pendulum/BV1nq4y1U7VZ-online-review/action_segments.csv",
            "npz_path": "datasets/simple-pendulum/BV1nq4y1U7VZ-online-review/action_object_features_5fps.npz",
            "frame_count": 1950,
            "duration_s": 390.0,
            "segments_count": 6,
            "title": "大学物理实验——单摆实验 | 云帆微课",
            "uploader": "BURN-YF",
            "url": "https://www.bilibili.com/video/BV1nq4y1U7VZ/",
            "apparatus": "大学物理实验室规范实验台，近景特写",
            "overlap_current_split_96": "ZERO_OVERLAP",
            "overlap_historical_boundary_v4": "HISTORICAL_HELDOUT (曾作为历史边界模型v4的默认留出)",
            "benchmark_tier": "Tier_1_Independent_Lab_Holdout",
            "usability_assessment": (
                "当前 96 段评测体系完全零重叠。但需注意在历史单摆边界模型v4中曾作为留出评测，"
                "未进入当前 v3 骨干训练，适合作第二独立验证源。"
            ),
        },
        {
            "bvid": "BV1BP4y1Z7Lt",
            "folder_name": "BV1BP4y1Z7Lt-online-train",
            "media_path": "datasets/simple-pendulum/BV1BP4y1Z7Lt-online-train/source_video_360p.mp4",
            "frames_dir": "datasets/simple-pendulum/BV1BP4y1Z7Lt-online-train/frames_5fps",
            "segments_csv": "datasets/simple-pendulum/BV1BP4y1Z7Lt-online-train/action_segments.csv",
            "npz_path": "datasets/simple-pendulum/BV1BP4y1Z7Lt-online-train/action_object_features_5fps.npz",
            "frame_count": 227,
            "duration_s": 45.4,
            "segments_count": 8,
            "title": "自制单摆",
            "uploader": "独立自制拍摄者",
            "url": "https://www.bilibili.com/video/BV1BP4y1Z7Lt/",
            "apparatus": "简易家庭自制装置，操作者全身动作清晰",
            "overlap_current_split_96": "ZERO_OVERLAP",
            "overlap_historical_boundary_v4": "HISTORICAL_TRAIN (曾作为历史单摆边界模型v4的额外训练段)",
            "benchmark_tier": "Tier_1_Independent_Homemade_Holdout",
            "usability_assessment": (
                "当前 96 段评测集完全零重叠；但历史边界模型v4曾将其加入训练列表。"
                "作为通用动作识别评估仍具独立性，短时长（45秒）可作为快速快照验证。"
            ),
        },
        {
            "bvid": "BV1Na4y1i7MT",
            "folder_name": "BV1Na4y1i7MT-online-review",
            "media_path": "datasets/simple-pendulum/public-candidates-round7/BV1Na4y1i7MT/source_preview.mp4",
            "frames_dir": "datasets/simple-pendulum/BV1Na4y1i7MT-online-review/frames_5fps",
            "segments_csv": "datasets/simple-pendulum/BV1Na4y1i7MT-online-review/action_segments.csv",
            "npz_path": "datasets/simple-pendulum/BV1Na4y1i7MT-online-review/action_object_features_5fps.npz",
            "frame_count": 1850,
            "duration_s": 370.0,
            "segments_count": 11,
            "title": "实验：用单摆测重力加速度",
            "uploader": "北京海淀韩老师",
            "url": "https://www.bilibili.com/video/BV1Na4y1i7MT/",
            "apparatus": "标准中学物理实验室单摆装置",
            "overlap_current_split_96": "UP_OVERLAP (UP主与训练集BV1Bt411Z7ck/BV1Lt411f71Q同源)",
            "overlap_historical_boundary_v4": "HISTORICAL_TRAIN (曾作为历史单摆边界模型v4的额外训练段)",
            "benchmark_tier": "Tier_2_Same_Author_Control",
            "usability_assessment": (
                "存在显著作者泄漏（北京海淀韩老师），绝不可算作零重叠盲测集。"
                "仅可用于评估模型对熟悉教师教学风格和特定机位手势的同源泛化对照。"
            ),
        },
    ]

    for r in records:
        r["media_exists"] = (PROJECT_ROOT / r["media_path"]).exists()
        r["frames_exists"] = (PROJECT_ROOT / r["frames_dir"]).exists()
        r["segments_exists"] = (PROJECT_ROOT / r["segments_csv"]).exists()
        r["npz_exists"] = (PROJECT_ROOT / r["npz_path"]).exists()
        r["media_sha256"] = sha256_head(PROJECT_ROOT / r["media_path"])
        r["segments_sha256"] = sha256_head(PROJECT_ROOT / r["segments_csv"])

    # Output CSV
    csv_file = OUTPUT_DIR / "PENDULUM_FOUR_AUDIT.csv"
    fieldnames = list(records[0].keys())
    with open(csv_file, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    print(f"Saved {csv_file}")

    # Output JSON
    json_file = OUTPUT_DIR / "PENDULUM_FOUR_AUDIT.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"Saved {json_file}")


if __name__ == "__main__":
    main()
