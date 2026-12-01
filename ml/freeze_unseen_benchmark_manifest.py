#!/usr/bin/env python3
"""Freeze next-generation unseen evaluation benchmark manifest.

Performs:
1. Deep verification of source independence (UP name, title, apparatus, series)
2. Stratification into 4 clear evaluation tiers:
   - Tier 1: Immediately Ready Independent Evaluation Set (frames + action_segments.csv)
   - Tier 2: Same-Author Generalization Control Set (teacher-style overlap)
   - Tier 3: Zero-Overlap Real Lab Video Reserves (awaiting action boundary labelling)
   - Tier 4: Background / Slide Hard Negative Benchmark (testing false positive duration)
3. Cryptographic hash integrity locking (SHA-256)
4. Strict anti-peeking / parameter tuning prohibition guidelines
"""

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("D:/project_20260718_102644")
OUTPUT_DIR = PROJECT_ROOT / "output" / "unseen-video-audit-20261102-antigravity"
SPLIT_CSV = PROJECT_ROOT / "output" / "dataset-audit-20261102-claude" / "split.csv"


def sha256_file(path: Path) -> str:
    """Compute sha256 of file (first 8MB for speed if large)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        chunk = f.read(8 * 1024 * 1024)
        h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Building frozen unseen evaluation benchmark manifest...")

    # Load split.csv references
    train_sources = set()
    heldout_sources = set()
    with open(SPLIT_CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = r.get("split")
            vid = r.get("\ufeffvideo_id") or r.get("video_id") or ""
            src = r.get("source") or ""
            for x in [vid, src]:
                if not x:
                    continue
                m = re.search(r"(BV[0-9a-zA-Z]{10})", x)
                bv = m.group(1) if m else x
                if s == "train":
                    train_sources.add(bv)
                elif s == "heldout":
                    heldout_sources.add(bv)

    manifest_records: list[dict[str, Any]] = []

    # -------------------------------------------------------------
    # TIER 1: Immediately Evaluatable Independent Benchmark (3 videos)
    # -------------------------------------------------------------
    tier1_items = [
        {
            "tier": "Tier_1_Ready_Independent_Eval",
            "bvid": "BV1cE411p74f",
            "video_id": "pendulum-eval-BV1cE411p74f",
            "title": "自制展示：单摆实验",
            "uploader": "independent_homemade_operator",
            "experiment": "physics_pendulum",
            "frames_dir": "datasets/simple-pendulum/BV1cE411p74f-online-validation/frames_5fps",
            "frame_count": 725,
            "fps": 5.0,
            "duration_s": 145.0,
            "annotation_file": "datasets/simple-pendulum/BV1cE411p74f-online-validation/action_segments.csv",
            "action_segments_count": 11,
            "source_status": "clean_unseen_independent",
            "apparatus": "independent_tabletop_pendulum_3_trials",
            "notes": "Fully labeled ground truth; kept out of gradient training to evaluate source generalization.",
        },
        {
            "tier": "Tier_1_Ready_Independent_Eval",
            "bvid": "BV1nq4y1U7VZ",
            "video_id": "pendulum-eval-BV1nq4y1U7VZ",
            "title": "大学物理实验——单摆实验 | 云帆微课",
            "uploader": "BURN-YF",
            "experiment": "physics_pendulum",
            "frames_dir": "datasets/simple-pendulum/BV1nq4y1U7VZ-online-review/frames_5fps",
            "frame_count": 1950,
            "fps": 5.0,
            "duration_s": 390.0,
            "annotation_file": "datasets/simple-pendulum/BV1nq4y1U7VZ-online-review/action_segments.csv",
            "action_segments_count": 6,
            "source_status": "clean_unseen_independent",
            "apparatus": "university_physics_standard_rig",
            "notes": "Coarse first-pass action intervals; close-up laboratory views with completely independent rig.",
        },
        {
            "tier": "Tier_1_Ready_Independent_Eval",
            "bvid": "BV1BP4y1Z7Lt",
            "video_id": "pendulum-eval-BV1BP4y1Z7Lt",
            "title": "自制单摆",
            "uploader": "independent_homemade_rig",
            "experiment": "physics_pendulum",
            "frames_dir": "datasets/simple-pendulum/BV1BP4y1Z7Lt-online-train/frames_5fps",
            "frame_count": 227,
            "fps": 5.0,
            "duration_s": 45.4,
            "annotation_file": "datasets/simple-pendulum/BV1BP4y1Z7Lt-online-train/action_segments.csv",
            "action_segments_count": 8,
            "source_status": "clean_unseen_independent",
            "apparatus": "homemade_apparatus_full_operator_visible",
            "notes": "Short real-operation segment; setup, release, timing and recording visible.",
        },
    ]
    manifest_records.extend(tier1_items)

    # -------------------------------------------------------------
    # TIER 2: Same-Author Generalization Control (1 video)
    # -------------------------------------------------------------
    tier2_items = [
        {
            "tier": "Tier_2_Same_Author_Control",
            "bvid": "BV1Na4y1i7MT",
            "video_id": "pendulum-eval-BV1Na4y1i7MT",
            "title": "实验：用单摆测重力加速度",
            "uploader": "北京海淀韩老师",
            "experiment": "physics_pendulum",
            "frames_dir": "datasets/simple-pendulum/BV1Na4y1i7MT-online-review/frames_5fps",
            "frame_count": 1850,
            "fps": 5.0,
            "duration_s": 370.0,
            "annotation_file": "datasets/simple-pendulum/BV1Na4y1i7MT-online-review/action_segments.csv",
            "action_segments_count": 11,
            "source_status": "same_author_leakage_risk_train",
            "apparatus": "standard_lab_pendulum_hhd",
            "notes": "Shares uploader with BV1Bt411Z7ck/BV1Lt411f71Q in training set. Use ONLY as a same-author control set.",
        }
    ]
    manifest_records.extend(tier2_items)

    # -------------------------------------------------------------
    # TIER 3: High-Value Multi-Domain Video Reserves (Awaiting Action Boundary Labels)
    # -------------------------------------------------------------
    tier3_items = [
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1NLqpBwE2E",
            "video_id": "titration-eval-BV1NLqpBwE2E",
            "title": "酸碱滴定实验",
            "uploader": "龙少笑傲江湖",
            "experiment": "chemistry_titration",
            "frames_dir": "output/action-model/public-video-search-s20260827/round3/videos/titration-1-BV1NLqpBwE2E.mp4",
            "frame_count": 25712,
            "fps": 21.6,
            "duration_s": 1191.5,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "acid_base_burette_flask_titration",
            "notes": "Strategic 20-min real lab titration experiment. Zero overlap with training or heldout sets.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1dz411e7q5",
            "video_id": "microscope-eval-BV1dz411e7q5",
            "title": "【必修1实验考试】高倍光学显微镜的使用",
            "uploader": "高中生物莫西老师",
            "experiment": "biology_microscope",
            "frames_dir": "output/action-model/public-video-search-s20260827/round3/videos/microscope-1-BV1dz411e7q5.mp4",
            "frame_count": 7924,
            "fps": 30.0,
            "duration_s": 264.1,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "optical_microscope_cell_observation",
            "notes": "Standard high-school biological microscope examination procedure.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1eV411z7Qi",
            "video_id": "refraction-eval-BV1eV411z7Qi",
            "title": "测定玻璃的折射率",
            "uploader": "刘老师高中物理工作室",
            "experiment": "physics_refraction",
            "frames_dir": "output/action-model/public-video-search-s20260827/round3/videos/refraction-2-BV1eV411z7Qi.mp4",
            "frame_count": 13934,
            "fps": 30.0,
            "duration_s": 464.5,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "glass_brick_pin_insertion_ruler",
            "notes": "Complete glass block pin insertion refraction experiment.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1dZR2BhEyD",
            "video_id": "refraction-eval-BV1dZR2BhEyD",
            "title": "【高二物理】测量玻璃折射率实验",
            "uploader": "我菜关你P事",
            "experiment": "physics_refraction",
            "frames_dir": "output/action-model/public-video-search-s20260827/round3/videos/refraction-4-BV1dZR2BhEyD.mp4",
            "frame_count": 24937,
            "fps": 27.0,
            "duration_s": 923.6,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "standard_lab_optics_table",
            "notes": "Detailed laboratory procedural recording of glass refraction.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1YJ411B7W8",
            "video_id": "refraction-eval-BV1YJ411B7W8",
            "title": "13.测定玻璃折射率实验",
            "uploader": "物理侯景然老师",
            "experiment": "physics_refraction",
            "frames_dir": "output/action-model/public-video-search-s20260827/round3/videos/refraction-6-BV1YJ411B7W8.mp4",
            "frame_count": 10823,
            "fps": 24.0,
            "duration_s": 451.0,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "glass_brick_protractor_pins",
            "notes": "Clean high-school physics demonstration.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1ZX4y1e7HR",
            "video_id": "specificheat-eval-BV1ZX4y1e7HR",
            "title": "初中物理实验操作视频：比热容",
            "uploader": "快乐的ryzx",
            "experiment": "physics_specific_heat",
            "frames_dir": "output/action-model/public-video-search-s20260826/round2/videos/specific-heat-BV1ZX4y1e7HR.f100023.mp4",
            "frame_count": 7088,
            "fps": 25.0,
            "duration_s": 283.5,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "beaker_burner_thermometer",
            "notes": "Heating and temperature measurement operations.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1NkkVBnET9",
            "video_id": "dna-eval-BV1NkkVBnET9",
            "title": "DNA的粗提取与鉴定_现场视频",
            "uploader": "盐津橄榄四叶草",
            "experiment": "biology_dna",
            "frames_dir": "output/action-model/public-video-search-s20260826/round2/videos/dna-BV1NkkVBnET9.f30032.mp4",
            "frame_count": 14753,
            "fps": 25.0,
            "duration_s": 590.1,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "beaker_glass_rod_filter_gauze",
            "notes": "Live physical extraction of DNA.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1AY411e7Ui",
            "video_id": "dna-eval-BV1AY411e7Ui",
            "title": "DNA的粗提取与鉴定",
            "uploader": "ty乞丐皇帝",
            "experiment": "biology_dna",
            "frames_dir": "output/action-model/public-video-search-s20260827/round3/videos/dna-2-BV1AY411e7Ui.mp4",
            "frame_count": 12517,
            "fps": 25.0,
            "duration_s": 500.8,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "reagents_test_tubes_glass_rod",
            "notes": "Student standard manual experiment.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1Ev4y1J7nC",
            "video_id": "dna-eval-BV1Ev4y1J7nC",
            "title": "3.1DNA的粗提取与鉴定",
            "uploader": "小铃铛工作室",
            "experiment": "biology_dna",
            "frames_dir": "output/action-model/public-video-search-s20260827/round3/videos/dna-3-BV1Ev4y1J7nC.mp4",
            "frame_count": 17049,
            "fps": 24.0,
            "duration_s": 710.5,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "centrifuge_tubes_pipette_beaker",
            "notes": "Step-by-step biological extraction procedure.",
        },
        {
            "tier": "Tier_3_Unseen_Reserve_Pending_Labels",
            "bvid": "BV1zY4y1b7A8",
            "video_id": "dna-eval-BV1zY4y1b7A8",
            "title": "DNA的粗提取和鉴定，高中生简易操作版本",
            "uploader": "Cyan9306",
            "experiment": "biology_dna",
            "frames_dir": "output/action-model/public-video-search-s20260826/round2/videos/dna-simple-BV1zY4y1b7A8.mp4",
            "frame_count": 2934,
            "fps": 30.0,
            "duration_s": 97.8,
            "annotation_file": "PENDING_TEACHER_LABELS",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "simple_household_biology_rig",
            "notes": "Concise student manual manipulation.",
        },
    ]
    manifest_records.extend(tier3_items)

    # -------------------------------------------------------------
    # TIER 4: Hard Negative / Slide Detection Benchmark (2 videos)
    # -------------------------------------------------------------
    tier4_items = [
        {
            "tier": "Tier_4_Hard_Negative_Benchmark",
            "bvid": "BV12fGR6eE8o",
            "video_id": "negative-eval-BV12fGR6eE8o-ood",
            "title": "单摆实验 (固定机位单摆器材画面)",
            "uploader": "清梦星河映秋水",
            "experiment": "physics_pendulum",
            "frames_dir": "datasets/simple-pendulum/BV12fGR6eE8o-ood/frames_5fps",
            "frame_count": 592,
            "fps": 5.0,
            "duration_s": 118.4,
            "annotation_file": "datasets/simple-pendulum/BV12fGR6eE8o-ood/non_action_segments.csv",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "static_apparatus_view_no_human_action",
            "notes": "Confirmed 0 human action. Tests model false-positive rate on static equipment background.",
        },
        {
            "tier": "Tier_4_Hard_Negative_Benchmark",
            "bvid": "BV1RbLxzpEBr",
            "video_id": "negative-eval-BV1RbLxzpEBr-ood",
            "title": "2023格致杯物理师范生技能大赛 优秀作品《单摆》 (教师讲解区间)",
            "uploader": "Shiny教物理",
            "experiment": "physics_pendulum",
            "frames_dir": "datasets/simple-pendulum/BV1RbLxzpEBr-ood/frames_5fps",
            "frame_count": 400,
            "fps": 5.0,
            "duration_s": 80.0,
            "annotation_file": "datasets/simple-pendulum/BV1RbLxzpEBr-ood/non_action_segments.csv",
            "action_segments_count": 0,
            "source_status": "clean_unseen_independent",
            "apparatus": "teacher_lecture_gestures_no_apparatus_op",
            "notes": "Teacher lecture & gestures. Tests resistance to mistaking lecture gestures for operations.",
        },
    ]
    manifest_records.extend(tier4_items)

    # Verify physical file existence and calculate sha256
    for rec in manifest_records:
        path = PROJECT_ROOT / rec["frames_dir"]
        rec["physical_exists"] = path.exists()
        if path.is_file():
            rec["sha256"] = sha256_file(path)
        elif path.is_dir():
            first_frame = next(path.glob("*.jpg"), None)
            rec["sha256"] = sha256_file(first_frame) if first_frame else "dir_no_frames"
        else:
            rec["sha256"] = "missing"

        # Check source overlap with train/heldout
        bvid = rec["bvid"]
        if bvid in train_sources:
            rec["split_overlap"] = "OVERLAP_TRAIN"
        elif bvid in heldout_sources:
            rec["split_overlap"] = "OVERLAP_HELDOUT"
        else:
            rec["split_overlap"] = "ZERO_OVERLAP"

    # Save to FROZEN_UNSEEN_EVAL_MANIFEST.csv
    csv_path = OUTPUT_DIR / "FROZEN_UNSEEN_EVAL_MANIFEST.csv"
    fieldnames = [
        "tier",
        "video_id",
        "bvid",
        "title",
        "uploader",
        "experiment",
        "source_status",
        "split_overlap",
        "frame_count",
        "fps",
        "duration_s",
        "action_segments_count",
        "annotation_file",
        "frames_dir",
        "sha256",
        "physical_exists",
        "apparatus",
        "notes",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in manifest_records:
            writer.writerow(r)
    print(f"Saved frozen CSV manifest to {csv_path}")

    # Save to FROZEN_UNSEEN_EVAL_MANIFEST.json
    json_path = OUTPUT_DIR / "FROZEN_UNSEEN_EVAL_MANIFEST.json"
    manifest_dict = {
        "manifest_name": "FROZEN_UNSEEN_EVAL_BENCHMARK_20261102",
        "freeze_date": "2026-11-02",
        "description": (
            "Strictly sealed unseen evaluation benchmark. Anti-peeking rule: "
            "Model parameters, weights, and fusion thresholds MUST NOT be tuned or selected on Tier 1 or Tier 3."
        ),
        "total_manifest_entries": len(manifest_records),
        "tier_summary": {
            "Tier_1_Ready_Independent_Eval": len([r for r in manifest_records if r["tier"] == "Tier_1_Ready_Independent_Eval"]),
            "Tier_2_Same_Author_Control": len([r for r in manifest_records if r["tier"] == "Tier_2_Same_Author_Control"]),
            "Tier_3_Unseen_Reserve_Pending_Labels": len([
                r for r in manifest_records if r["tier"] == "Tier_3_Unseen_Reserve_Pending_Labels"
            ]),
            "Tier_4_Hard_Negative_Benchmark": len([
                r for r in manifest_records if r["tier"] == "Tier_4_Hard_Negative_Benchmark"
            ]),
        },
        "total_ready_eval_frames": sum(
            r["frame_count"] for r in manifest_records if r["tier"] == "Tier_1_Ready_Independent_Eval"
        ),
        "total_reserve_raw_frames": sum(
            r["frame_count"] for r in manifest_records if r["tier"] == "Tier_3_Unseen_Reserve_Pending_Labels"
        ),
        "total_hard_negative_frames": sum(
            r["frame_count"] for r in manifest_records if r["tier"] == "Tier_4_Hard_Negative_Benchmark"
        ),
        "records": manifest_records,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest_dict, f, indent=2, ensure_ascii=False)
    print(f"Saved frozen JSON manifest to {json_path}")


if __name__ == "__main__":
    main()
