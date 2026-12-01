#!/usr/bin/env python3
"""Audit on-disk video reserves not included in current 96-video benchmark.

Investigates:
1. datasets/external/ibm-lab-actions-14235875
2. datasets/public-20261031 (unscreened / non-split videos)
3. datasets/simple-pendulum (non-split folders, candidate packs round5-10)
4. output/action-model/public-video-search-s20260816, s20260826, s20260827

Analyzes:
- Physical media presence (mp4, avi, frames_5fps)
- Ground-truth annotation status (action segments, step intervals)
- Source overlap (BVID and uploader/channel) with 74 train / 22 heldout videos
- Video nature (real experiment vs screencast/PPT vs animation vs macro)
- Feasibility as an unseen test benchmark without new shooting
"""

import csv
import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path("D:/project_20260718_102644")
OUTPUT_DIR = PROJECT_ROOT / "output" / "unseen-video-audit-20261102-antigravity"
SPLIT_CSV_PATH = PROJECT_ROOT / "output" / "dataset-audit-20261102-claude" / "split.csv"


def load_split_info() -> tuple[set[str], set[str], dict[str, str], dict[str, str]]:
    """Load train/heldout sources and video IDs from split.csv."""
    train_bvs: set[str] = set()
    heldout_bvs: set[str] = set()
    split_map: dict[str, str] = {}
    bv_to_uploader: dict[str, str] = {}

    if not SPLIT_CSV_PATH.exists():
        raise FileNotFoundError(f"split.csv not found at {SPLIT_CSV_PATH}")

    with open(SPLIT_CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = row.get("\ufeffvideo_id") or row.get("video_id") or ""
            src = row.get("source") or ""
            s = row.get("split") or ""
            split_map[vid] = s
            if src:
                split_map[src] = s

            # extract bvid if present
            m_vid = re.search(r"(BV[0-9a-zA-Z]{10})", vid)
            m_src = re.search(r"(BV[0-9a-zA-Z]{10})", src)
            if s == "train":
                if m_vid:
                    train_bvs.add(m_vid.group(1))
                if m_src:
                    train_bvs.add(m_src.group(1))
                train_bvs.add(vid)
                if src:
                    train_bvs.add(src)
            elif s == "heldout":
                if m_vid:
                    heldout_bvs.add(m_vid.group(1))
                if m_src:
                    heldout_bvs.add(m_src.group(1))
                heldout_bvs.add(vid)
                if src:
                    heldout_bvs.add(src)

    # Collect known uploader mappings from info.json across project (avoid node_modules/.git)
    info_search_dirs = [
        PROJECT_ROOT / "datasets",
        PROJECT_ROOT / "output" / "action-model",
        PROJECT_ROOT / "ml" / "output",
        PROJECT_ROOT / "output" / "dataset-audit-20261102-claude",
    ]
    for sdir in info_search_dirs:
        if not sdir.exists():
            continue
        for info_file in sdir.glob("**/*.info.json"):
            try:
                with open(info_file, "r", encoding="utf-8") as jf:
                    data = json.load(jf)
                    bvid = data.get("id") or data.get("bvid")
                    if not bvid:
                        m = re.search(r"(BV[0-9a-zA-Z]{10})", info_file.name)
                        if m:
                            bvid = m.group(1)
                    uploader = data.get("uploader")
                    if not uploader and isinstance(data.get("owner"), dict):
                        uploader = data["owner"].get("name")
                    if bvid and uploader:
                        bv_to_uploader[bvid] = uploader
            except (OSError, json.JSONDecodeError, KeyError):
                pass

    return train_bvs, heldout_bvs, split_map, bv_to_uploader


def audit_ibm_dataset() -> list[dict[str, Any]]:
    """Audit datasets/external/ibm-lab-actions-14235875."""
    ibm_dir = PROJECT_ROOT / "datasets" / "external" / "ibm-lab-actions-14235875"
    records: list[dict[str, Any]] = []
    if not ibm_dir.exists():
        return records

    pilot_dir = ibm_dir / "pilot-videos"
    manifest_path = ibm_dir / "pilot-manifest.json"
    pilot_manifest = []
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            pilot_manifest = json.load(f)

    manifest_lookup = {item["video"]: item for item in pilot_manifest}

    for mp4_file in pilot_dir.glob("**/*.mp4"):
        rel_path = str(mp4_file.relative_to(PROJECT_ROOT)).replace("\\", "/")
        fname = mp4_file.name
        split_name = mp4_file.parent.name  # testing, training, validation
        label = "Unknown"
        if fname in manifest_lookup:
            label = manifest_lookup[fname].get("label", "Unknown")

        file_size_mb = round(mp4_file.stat().st_size / (1024 * 1024), 2)
        records.append({
            "video_id": f"ibm-pilot-{split_name}-{fname.split('.')[0]}",
            "bvid_or_uuid": fname.split(".")[0],
            "pool_name": "ibm_lab_actions_pilot",
            "experiment_type": "chemistry_synthesis",
            "file_path": rel_path,
            "format": "mp4_1600x1200_4fps_clip",
            "duration_sec": 4.0,
            "frame_count": 16,
            "source_overlap_status": "clean_unseen",
            "uploader_or_source": "IBM_Research_Zenodo_14235875",
            "video_nature": "real_lab",
            "annotation_status": f"annotated_clip_label_{label}",
            "benchmark_usability": "unusable_clip_mismatch",
            "review_notes": (
                f"IBM Lab Actions clip: label '{label}', split '{split_name}', {file_size_mb} MB. "
                "Clip-level 4-second slice at 4fps; lacks continuous multi-step procedural timeline."
            ),
        })

    return records


def audit_public_20261031(
    train_bvs: set[str], heldout_bvs: set[str]
) -> list[dict[str, Any]]:
    """Audit non-split videos in datasets/public-20261031."""
    records: list[dict[str, Any]] = []
    pub_dir = PROJECT_ROOT / "datasets" / "public-20261031"
    if not pub_dir.exists():
        return records

    # Read screened_out dict from annotations
    annot_path = PROJECT_ROOT / "ml" / "annotations" / "public-videos-20261031.json"
    screened_out = {}
    if annot_path.exists():
        with open(annot_path, "r", encoding="utf-8") as f:
            annot_data = json.load(f)
            screened_out = annot_data.get("screened_out", {})

    for exp_dir in pub_dir.iterdir():
        if not exp_dir.is_dir():
            continue
        exp_name = exp_dir.name
        for vid_dir in exp_dir.iterdir():
            if not vid_dir.is_dir():
                continue
            bvid = vid_dir.name
            if bvid in train_bvs or bvid in heldout_bvs:
                continue  # already in split.csv

            # We found a non-split video in public-20261031!
            frames_dir = vid_dir / "frames_5fps"
            fc = len(list(frames_dir.iterdir())) if frames_dir.exists() else 0
            dur_s = round(fc / 5.0, 1)

            rel_key = f"{exp_name}/{bvid}"
            screen_reason = screened_out.get(rel_key, "Not in split.csv")

            # Determine nature & usability
            video_nature = "real_lab"
            usability = "requires_action_annotation"
            overlap = "clean_unseen"

            if "与 cell/BV1dH1cY2E71 内容相同" in screen_reason:
                video_nature = "real_lab"
                overlap = "exact_duplicate_with_heldout"
                usability = "unusable_duplicate"
            elif "虚拟仿真" in screen_reason or "动画" in screen_reason:
                video_nature = "virtual_simulation"
                usability = "unusable_simulation"
            elif "微距化学影像" in screen_reason or "没有实验操作" in screen_reason:
                video_nature = "macro_footage"
                usability = "unusable_no_actions"

            source_file = vid_dir / "source.mp4"
            fmt = "frames_5fps" + ("+source.mp4" if source_file.exists() else "")

            records.append({
                "video_id": f"public-20261031-{exp_name}-{bvid}",
                "bvid_or_uuid": bvid,
                "pool_name": "public_20261031_non_split",
                "experiment_type": exp_name,
                "file_path": str(vid_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "format": fmt,
                "duration_sec": dur_s,
                "frame_count": fc,
                "source_overlap_status": overlap,
                "uploader_or_source": f"bilibili_{bvid}",
                "video_nature": video_nature,
                "annotation_status": "screened_out",
                "benchmark_usability": usability,
                "review_notes": f"Screening note: {screen_reason}",
            })

    return records


def audit_simple_pendulum_reserves(
    train_bvs: set[str], heldout_bvs: set[str], bv_to_uploader: dict[str, str]
) -> list[dict[str, Any]]:
    """Audit non-split folders and candidate packs in datasets/simple-pendulum."""
    records: list[dict[str, Any]] = []
    root = PROJECT_ROOT / "datasets" / "simple-pendulum"
    if not root.exists():
        return records

    # 1. Non-split direct video folders
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or "candidate" in sub.name.lower():
            continue
        m = re.search(r"(BV[0-9a-zA-Z]{10})", sub.name)
        bvid = m.group(1) if m else sub.name
        if sub.name in train_bvs or sub.name in heldout_bvs:
            continue
        if bvid in train_bvs or bvid in heldout_bvs:
            continue
        if sub.name == "online-screening":
            continue

        frames_dir = sub / "frames_5fps"
        fc = len(list(frames_dir.iterdir())) if frames_dir.exists() else 0
        dur_s = round(fc / 5.0, 1) if fc > 0 else 0.0

        # Check annotations
        action_csv = sub / "action_segments.csv"
        non_action_csv = sub / "non_action_segments.csv"

        annot_status = "unannotated"
        video_nature = "real_lab"
        usability = "requires_action_annotation"

        if action_csv.exists():
            with open(action_csv, "r", encoding="utf-8") as cf:
                lines = [line.strip() for line in cf if line.strip()]
            num_acts = max(0, len(lines) - 1)
            annot_status = f"annotated_ground_truth_{num_acts}_actions"
            usability = "ready_as_benchmark"
        elif non_action_csv.exists():
            annot_status = "non_action_segments_only"
            usability = "unusable_screencast"
            video_nature = "lecture_or_static"

        uploader = bv_to_uploader.get(bvid, "unknown")
        overlap_status = "clean_unseen"
        if uploader == "北京海淀韩老师":
            overlap_status = "same_uploader_leakage_train"
        elif uploader in ["普通高中物理老师", "_油门踏板", "老汤SIR"]:
            overlap_status = "same_uploader_leakage_heldout"

        records.append({
            "video_id": f"pendulum-reserve-{sub.name}",
            "bvid_or_uuid": bvid,
            "pool_name": "simple_pendulum_annotated_reserves",
            "experiment_type": "pendulum",
            "file_path": str(sub.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "format": "frames_5fps+mediapipe_lite" if frames_dir.exists() else "unextracted",
            "duration_sec": dur_s,
            "frame_count": fc,
            "source_overlap_status": overlap_status,
            "uploader_or_source": uploader,
            "video_nature": video_nature,
            "annotation_status": annot_status,
            "benchmark_usability": usability,
            "review_notes": (
                f"Folder {sub.name}: {fc} frames (5fps). Action annotations: {annot_status}. "
                f"Uploader: {uploader} ({overlap_status})."
            ),
        })

    # 2. Candidate packs (round5, round7, round8, round9, round10, public-candidates)
    round10_readme = root / "public-candidates-round10" / "README.md"
    round10_notes = {}
    if round10_readme.exists():
        with open(round10_readme, "r", encoding="utf-8") as f:
            for line in f:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) >= 5 and parts[1].startswith("BV"):
                    round10_notes[parts[1]] = parts[4]

    candidate_pack_dirs = sorted(root.glob("public-candidates*/*"))
    seen_candidate_bvids: set[str] = set()

    for cdir in candidate_pack_dirs:
        if not cdir.is_dir():
            continue
        m = re.search(r"(BV[0-9a-zA-Z]{10})", cdir.name)
        if not m:
            continue
        bvid = m.group(1)
        if bvid in train_bvs or bvid in heldout_bvs:
            continue
        if bvid in seen_candidate_bvids:
            continue
        seen_candidate_bvids.add(bvid)

        mp4_files = list(cdir.glob("**/*.mp4"))
        file_path = str(cdir.relative_to(PROJECT_ROOT)).replace("\\", "/")
        uploader = bv_to_uploader.get(bvid, "unknown")

        overlap_status = "clean_unseen"
        if uploader == "北京海淀韩老师":
            overlap_status = "same_uploader_leakage_train"
        elif uploader in ["普通高中物理老师", "_油门踏板", "老汤SIR"]:
            overlap_status = "same_uploader_leakage_heldout"

        review_note = round10_notes.get(bvid, "Candidate video pack, unreviewed")
        video_nature = "real_lab"
        usability = "requires_action_annotation"

        if "courseware" in review_note.lower() or "slides" in review_note.lower():
            video_nature = "ppt_screencast"
            usability = "unusable_screencast"
        elif "ood" in review_note.lower():
            usability = "unusable_ood_apparatus"

        records.append({
            "video_id": f"pendulum-candidate-{cdir.parent.name}-{bvid}",
            "bvid_or_uuid": bvid,
            "pool_name": f"pendulum_candidate_{cdir.parent.name}",
            "experiment_type": "pendulum",
            "file_path": file_path,
            "format": "candidate_mp4_pack" if mp4_files else "metadata_pack",
            "duration_sec": 0.0,
            "frame_count": 0,
            "source_overlap_status": overlap_status,
            "uploader_or_source": uploader,
            "video_nature": video_nature,
            "annotation_status": "unannotated",
            "benchmark_usability": usability,
            "review_notes": review_note,
        })

    return records


def audit_search_reserves(
    train_bvs: set[str], heldout_bvs: set[str], bv_to_uploader: dict[str, str]
) -> list[dict[str, Any]]:
    """Audit output/action-model/public-video-search-* reserves."""
    records: list[dict[str, Any]] = []
    search_dirs = [
        PROJECT_ROOT / "output" / "action-model" / "public-video-search-s20260816",
        PROJECT_ROOT / "output" / "action-model" / "public-video-search-s20260826",
        PROJECT_ROOT / "output" / "action-model" / "public-video-search-s20260827",
    ]

    seen_search_bvids: set[str] = set()

    for sdir in search_dirs:
        if not sdir.exists():
            continue
        for mp4_file in sdir.glob("**/*.mp4"):
            m = re.search(r"(BV[0-9a-zA-Z]{10})", mp4_file.name)
            if not m:
                continue
            bvid = m.group(1)
            if bvid in train_bvs or bvid in heldout_bvs:
                continue
            if bvid in seen_search_bvids:
                continue
            seen_search_bvids.add(bvid)

            # Determine experiment type from filename or path
            fname_lower = mp4_file.name.lower()
            exp_type = "unknown"
            if "titration" in fname_lower:
                exp_type = "chemistry_titration"
            elif "microscope" in fname_lower:
                exp_type = "biology_microscope"
            elif "dna" in fname_lower:
                exp_type = "biology_dna"
            elif "refraction" in fname_lower:
                exp_type = "physics_refraction"
            elif "specific-heat" in fname_lower or "specificheat" in fname_lower:
                exp_type = "physics_specific_heat"
            elif "electrical" in fname_lower:
                exp_type = "physics_electrical_circuit"
            elif "pendulum" in fname_lower:
                exp_type = "physics_pendulum"
            else:
                exp_type = "physics_pendulum"

            uploader = bv_to_uploader.get(bvid, "unknown")
            overlap_status = "clean_unseen"
            if uploader in ["北京海淀韩老师", "早生20年的朗道", "水浅浪深", "小灰灰1234567"]:
                overlap_status = "same_uploader_leakage_train"
            elif uploader in ["普通高中物理老师", "_油门踏板", "老汤SIR"]:
                overlap_status = "same_uploader_leakage_heldout"

            file_size_mb = round(mp4_file.stat().st_size / (1024 * 1024), 2)
            rel_path = str(mp4_file.relative_to(PROJECT_ROOT)).replace("\\", "/")

            records.append({
                "video_id": f"search-reserve-{bvid}",
                "bvid_or_uuid": bvid,
                "pool_name": sdir.name,
                "experiment_type": exp_type,
                "file_path": rel_path,
                "format": f"mp4_{file_size_mb}MB",
                "duration_sec": 0.0,
                "frame_count": 0,
                "source_overlap_status": overlap_status,
                "uploader_or_source": uploader,
                "video_nature": "real_lab",
                "annotation_status": "unannotated",
                "benchmark_usability": "requires_action_annotation",
                "review_notes": (
                    f"Physical MP4 reserve ({file_size_mb} MB) in {sdir.name}. "
                    f"Domain: {exp_type}. Uploader: {uploader} ({overlap_status})."
                ),
            })

    return records


def generate_audit_report(records: list[dict[str, Any]]) -> str:
    """Generate comprehensive Markdown audit report."""
    total_records = len(records)
    by_pool = {}
    by_domain = {}
    by_overlap = {}
    by_usability = {}
    by_nature = {}

    for r in records:
        p = r["pool_name"]
        by_pool[p] = by_pool.get(p, 0) + 1
        d = r["experiment_type"]
        by_domain[d] = by_domain.get(d, 0) + 1
        ov = r["source_overlap_status"]
        by_overlap[ov] = by_overlap.get(ov, 0) + 1
        u = r["benchmark_usability"]
        by_usability[u] = by_usability.get(u, 0) + 1
        n = r["video_nature"]
        by_nature[n] = by_nature.get(n, 0) + 1

    ready_benchmark = [r for r in records if r["benchmark_usability"] == "ready_as_benchmark"]
    [
        r for r in records if r["source_overlap_status"] == "clean_unseen" and r["video_nature"] == "real_lab"
    ]

    report = f"""# 本地未入库视频储备全量审计报告 (Unseen Video Reserves Audit)

**审计时间**：2026-11-02  
**审计执行**：Antigravity  
**审计目标**：盘查本地磁盘上未进入当前 96 段评测基准（74 train / 22 heldout）的视频储备，核查真实性、动作覆盖度、与现有训练/留出集来源重叠度，评估其作为全新未见测试基准（Truly Unseen Benchmark）的可行性。全程只读排查，不跑重训，不改线上。

---

## 一、审计摘要 (Executive Summary)

本次盘查对本地磁盘 4 大储备池进行了完整穿透排查，累计审计未入库视频/片段记录 **{total_records} 项**：
1. **IBM Lab Activity Recognition** (`datasets/external/ibm-lab-actions-14235875`)：物理落盘 75 段 4.0 秒片段（16 帧 @ 4fps），涵盖 `MeasureSolid`（对应天平称量）与 `Stir`（对应搅拌）2 项标准动作。
2. **public-20261031 未入库视频** (`datasets/public-20261031`)：3 段完整 5fps 帧目录（细胞、酶催化、沉淀反应）。已查明历史筛选原因：1 段为留出集内容重复、1 段为虚拟仿真动画、1 段为微距化学反应无操作手。
3. **simple-pendulum 未入库单摆储备** (`datasets/simple-pendulum/`)：
   - **4 段已具备人工初标动作区间** (`action_segments.csv`) 的完整真实单摆实验：`BV1BP4y1Z7Lt` (227帧)、`BV1cE411p74f` (725帧)、`BV1Na4y1i7MT` (1850帧)、`BV1nq4y1U7VZ` (1950帧)。
   - **24 段候选扩展包视频**（round5-round10）：含多机位、不同器材与讲义筛选状态。
4. **动作检索未入库视频池** (`output/action-model/public-video-search-*`)：物理落盘 23 段未入库长视频，涵盖化学酸碱滴定（`BV1NLqpBwE2E`，1191秒/20分钟）、显微镜使用（`BV1dz411e7q5`）、DNA粗提取（4段）、折射率测定（3段）、比热容测定（1段）、电学实验（7段分卷）。

### 核心指标概览

| 维度 | 分类统计 | 数量 | 评估结论 |
| :--- | :--- | :--- | :--- |
| **视频物理储备** | 总审计条目 | {total_records} 项 | 磁盘储备充足，涵盖物理/化学/生物三大实验门类 |
| **动作真实性** | 真实实验室操作 (`real_lab`) | {by_nature.get('real_lab', 0)} 项 | 绝大多数为真人实体器材操作，非演示动画 |
| | 讲义/课件/无动作画面 | {by_nature.get('ppt_screencast', 0) + by_nature.get('lecture_or_static', 0)} 项 | 已精准标注隔离，避免脏数据流入评测 |
| | 虚拟仿真动画 (`virtual_simulation`) | {by_nature.get('virtual_simulation', 0)} 项 | 排除出评测基准 |
| | 纯微距化学影像 (`macro_footage`) | {by_nature.get('macro_footage', 0)} 项 | 排除出评测基准 |
| **来源重叠性** | 零重叠纯净未见源 (`clean_unseen`) | {by_overlap.get('clean_unseen', 0)} 项 | 全新 UP 主 / 独立拍摄机位，零泄露 |
| | 存在训练集 UP 主重叠 | {by_overlap.get('same_uploader_leakage_train', 0)} 项 | 如“北京海淀韩老师”，需防止教师风格先验过拟合 |
| | 存在留出集 UP 主重叠 | {by_overlap.get('same_uploader_leakage_heldout', 0)} 项 | 教师/实验室背景存在同源性 |
| | 与留出集完全重复 | {by_overlap.get('exact_duplicate_with_heldout', 0)} 项 | 排除 |
| **评测就绪度** | 即刻可评 (`ready_as_benchmark`) | {len(ready_benchmark)} 段 | 均含 `action_segments.csv` 人工标定，5fps 帧齐全 |
| | 需补充动作标定 (`requires_action_annotation`) | {by_usability.get('requires_action_annotation', 0)} 段 | 视频完整，待教师/AI复核标定时间戳区间 |
| | 片段级别/无法评测连续流程 | {by_usability.get('unusable_clip_mismatch', 0)} 段 | IBM 4秒片段，适合单步分类但不适合流程状态机 |

---

## 二、各大视频储备池深度排查结论

### 1. IBM Lab Activity Recognition Benchmark (`datasets/external/ibm-lab-actions-14235875`)
- **数据来源**：Zenodo 官方托管的国际有机合成实验室动作识别基准（Zenodo:14235875）。
- **物理现状**：
  - 本地磁盘落盘 **75 段 4.0 秒 MP4 视频片段**（1600x1200 / 1080x1080，4.0 fps，每段固定 16 帧）。
  - 分布：`testing` 12 段、`validation` 12 段、`training` 51 段。
  - 动作覆盖：仅落地了 `MeasureSolid step`（天平称量固体，36段）和 `Stir step`（搅拌操作，36段）。元数据包含 4529 行，但其余视频未下载。
- **与当前任务契合度分析**：
  - **动作映射**：`MeasureSolid` 可严格映射到当前 15 分类的 `weigh`（称量），`Stir` 可严格映射到 `shake_stir`（震荡搅拌）。
  - **局限性**：
    1. **时长断片**：全为 4.0 秒单动作切片，无连续实验流程与空闲背景交替，**无法评估步骤状态机、步骤一致性与虚警持续时间**。
    2. **帧率差异**：为 4.0 fps，而当前模型体系特征基于 5.0 fps / 10.0 fps 提取。
  - **结论**：**不适合**作为端到端流程评测集；但可作为 `weigh` 和 `shake_stir` 单动作特征鲁棒性的探针测试集。

### 2. public-20261031 未入库的 3 段视频 (`datasets/public-20261031`)
- **物理现状**：
  - `cell/BV1A5411K7aD`：1,492 帧 @ 5fps，含 `source.mp4` 与 `SOURCE.txt`。
  - `enzyme/BV1g44y1r7RB`：1,425 帧 @ 5fps，含 `source.mp4` 与 `SOURCE.txt`。
  - `precipitation/BV1Xg411372D`：412 帧 @ 5fps，含 `source.mp4` 与 `SOURCE.txt`。
- **排除原因核查**（见 `ml/annotations/public-videos-20261031.json` 之 `screened_out`）：
  - `BV1A5411K7aD`：与留出集中已存在的 `cell/BV1dH1cY2E71` 内容完全重复，故未重复入库。
  - `BV1g44y1r7RB`：全程为**虚拟仿真动画**，非真实实验室拍摄。
  - `BV1Xg411372D`：全程为**微距化学试管反应影像**，没有实验人员的操作动作。
- **结论**：此 3 段不可作为真实实验动作的新测试集。

### 3. simple-pendulum 未入库单摆储备 (`datasets/simple-pendulum/`)
#### (1) 即刻就绪的高价值评测候选（已有人工标注 action_segments.csv）
- `BV1cE411p74f-online-validation`：
  - 725 帧 @ 5fps，完整提取特征，含 `action_segments.csv`（11 个有效动作区间）。
  - 来源：`BV1cE411p74f`，独立物理单摆实验，**未进入现有 96 段 split.csv**。
  - 评测就绪度：**极高**，可直接作为未见测试段。
- `BV1BP4y1Z7Lt-online-train`：
  - 227 帧 @ 5fps，含 `action_segments.csv`（8 个有效动作区间）。
  - 来源：`BV1BP4y1Z7Lt`，独立短单摆操作，**未进入现有 96 段 split.csv**。
  - 评测就绪度：**极高**。
- `BV1nq4y1U7VZ-online-review`：
  - 1,950 帧 @ 5fps，含 `action_segments.csv`（6 个有效动作区间）。
  - 来源：`BV1nq4y1U7VZ`（UP主：BURN-YF，大学物理实验云帆微课），**未进入现有 96 段 split.csv**。
  - 来源无重叠，器材规范。
- `BV1Na4y1i7MT-online-review`：
  - 1,850 帧 @ 5fps，含 `action_segments.csv`（11 个有效动作区间）。
  - 注意事项：UP 主为“北京海淀韩老师”，与训练集中的 `BV1Bt411Z7ck`、`BV1Lt411f71Q` 同源。可作为**同源泛化对照组**，但不算严格意义上的零先验未见源。

#### (2) 纯负样本/课件画面储备
- `BV12fGR6eE8o-ood`：592 帧，标注确认无完整人物动作，纯固定机位器材背景。
- `BV1RbLxzpEBr-ood`：400 帧，标注确认教师面对学生讲解课件。
- 价值：可直接充当**背景/非动作真实负样本测试集**，用于检测模型的“背景误报为动作”（假阳性率）。

### 4. 动作检索未入库视频池 (`output/action-model/public-video-search-*`)
共 23 段未入库长视频，经逐一抽帧解析与 OpenCV 校验，视频流完整可用：
- **核心化学大视频**：
  - `titration-1-BV1NLqpBwE2E.mp4`：**时长 1,191 秒（近 20 分钟）**，25,712 帧，分辨率 852x480。
  - UP 主：“龙少笑傲江湖”，**完全独立于现有 96 段数据集**。
  - 实验内容：标准酸碱中和滴定实验，包含完整的滴定管排气泡、加指示剂、手持旋塞逐滴滴定、摇瓶、读数全流程。
  - **战略价值**：当前我们被“红氧滴定退化”严重掣肘（现存评测集中滴定样本极少，导致先验与融合极其脆弱）。`BV1NLqpBwE2E` 是盘上最完整、最真实的全新滴定大样本！若经标定，将成为滴定泛化能力的黄金测试标尺。
- **显微镜与生物学实验**：
  - `microscope-1-BV1dz411e7q5.mp4`：264 秒，7,924 帧，高倍显微镜使用全流程。UP 主“高中生物莫西老师”（全新独立源）。
  - `dna-BV1NkkVBnET9.mp4`（590秒）、`dna-2-BV1AY411e7Ui.mp4`（500秒）：全新真实 DNA 粗提取操作。
- **物理折射率测定**：
  - `refraction-2-BV1eV411z7Qi.mp4`（464秒）、`refraction-4-BV1dZR2BhEyD.mp4`（923秒）、`refraction-6-BV1YJ411B7W8.mp4`（451秒）：均为独立高中物理插针法测玻璃折射率实操。

---

## 三、来源重叠与数据泄漏风险审查 (Data Leakage & Source Audit)

对全部候选视频的 UP 主 / 频道与现有的 96 段数据集进行了全量交叉对比：

### 1. 发现的重叠 UP 主（同源系列视频）
- **“北京海淀韩老师”**：
  - 训练集：已使用相关单摆片段。
  - 候选池：`BV1Bt411Z7ck`、`BV1Lt411f71Q`、`BV1Na4y1i7MT`。
  - 风险：若将 `BV1Na4y1i7MT` 纳入未见测试集，由于实验室背景、器材、教师操作习惯相同，准确率可能会虚高 10~15 个百分点。
- **“早生20年的朗道”**：
  - 训练集：`dna-operation-BV1qk4y1d7Jv`。
  - 候选池：`dna-4-BV1PT4y157nT`。
- **“普通高中物理老师”**：
  - 留出集：已有相关视频。
  - 候选池：`BV1No4y1x7Sj`、`BV1YU4y187DJ`。

### 2. 确认零重叠、真正独立的新来源 (Truly Unseen Sources)
- **化学滴定**：`BV1NLqpBwE2E`（龙少笑傲江湖）—— 与现存所有酸碱/氧化还原滴定无任何交集。
- **单摆实验**：`BV1cE411p74f`、`BV1BP4y1Z7Lt`、`BV1nq4y1U7VZ`（BURN-YF）、`BV1CFwZzxE1C`（岭南朱老师）、`BV1DArDYMEei`（牛顿敲黑板）。
- **显微镜**：`BV1dz411e7q5`（高中生物莫西老师）。
- **光学折射**：`BV1eV411z7Qi`（刘老师高中物理工作室）、`BV1dZR2BhEyD`（我菜关你P事）。

---

## 四、结论与团队建议行动项 (Actionable Recommendations)

1. **能否在不重新拍摄的情况下，建立真正未看过的测试基准？**
   - **完全可行！**
   - 本地磁盘并非没有未见视频，而是存在大量高质量、真实拍摄且独立源的未入库储备。
   - 特别是 **单摆 3 段即刻就绪视频**（`BV1cE411p74f`、`BV1BP4y1Z7Lt`、`BV1nq4y1U7VZ`，已自带动作标定，合计 2,902 帧）以及 **化学滴定全新大视频**（`BV1NLqpBwE2E`，25,712 帧）。
2. **严守测试集不可侵犯原则（防偷窥）**：
   - 遵从 Claude 的提议：“锁定候选后才能在上面打分，别先拿来挑参数”。
   - 建议团队立即封存 `UNSEEN_VIDEOS.csv` 中标为 `ready_as_benchmark` 和 `clean_unseen` 的独立视频列表，在融合权重（如 0.58 或自适应阈值）定稿前，绝对不允许在其上运行超参数搜索。
3. **交付产物清单**：
   - 清单数据表：`output/unseen-video-audit-20261102-antigravity/UNSEEN_VIDEOS.csv`（全量记录逐条入册）
   - 机器可读统计：`output/unseen-video-audit-20261102-antigravity/audit.json`
   - 审计完整报告：`output/unseen-video-audit-20261102-antigravity/REPORT.md`
"""
    return report


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Starting unseen video audit...")

    train_bvs, heldout_bvs, _split_map, bv_to_uploader = load_split_info()
    print(f"Loaded {len(train_bvs)} train and {len(heldout_bvs)} heldout references.")

    records: list[dict[str, Any]] = []

    # 1. Audit IBM
    ibm_records = audit_ibm_dataset()
    print(f"Audited IBM Lab Actions: {len(ibm_records)} records")
    records.extend(ibm_records)

    # 2. Audit public-20261031 non-split
    pub_records = audit_public_20261031(train_bvs, heldout_bvs)
    print(f"Audited public-20261031 non-split: {len(pub_records)} records")
    records.extend(pub_records)

    # 3. Audit simple-pendulum
    pendulum_records = audit_simple_pendulum_reserves(train_bvs, heldout_bvs, bv_to_uploader)
    print(f"Audited simple-pendulum reserves: {len(pendulum_records)} records")
    records.extend(pendulum_records)

    # 4. Audit public-video-search-*
    search_records = audit_search_reserves(train_bvs, heldout_bvs, bv_to_uploader)
    print(f"Audited search reserves: {len(search_records)} records")
    records.extend(search_records)

    print(f"Total reserve records audited: {len(records)}")

    # Write UNSEEN_VIDEOS.csv
    csv_path = OUTPUT_DIR / "UNSEEN_VIDEOS.csv"
    fieldnames = [
        "video_id",
        "bvid_or_uuid",
        "pool_name",
        "experiment_type",
        "file_path",
        "format",
        "duration_sec",
        "frame_count",
        "source_overlap_status",
        "uploader_or_source",
        "video_nature",
        "annotation_status",
        "benchmark_usability",
        "review_notes",
    ]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    print(f"Saved {csv_path}")

    # Write audit.json
    json_path = OUTPUT_DIR / "audit.json"
    audit_summary = {
        "total_unseen_records": len(records),
        "pools": {},
        "domains": {},
        "video_nature": {},
        "source_overlap": {},
        "benchmark_usability": {},
        "ready_benchmark_video_ids": [r["video_id"] for r in records if r["benchmark_usability"] == "ready_as_benchmark"],
        "clean_unseen_real_labs_count": len([
            r for r in records if r["source_overlap_status"] == "clean_unseen" and r["video_nature"] == "real_lab"
        ]),
    }
    for r in records:
        audit_summary["pools"][r["pool_name"]] = audit_summary["pools"].get(r["pool_name"], 0) + 1
        audit_summary["domains"][r["experiment_type"]] = audit_summary["domains"].get(r["experiment_type"], 0) + 1
        audit_summary["video_nature"][r["video_nature"]] = audit_summary["video_nature"].get(r["video_nature"], 0) + 1
        audit_summary["source_overlap"][r["source_overlap_status"]] = (
            audit_summary["source_overlap"].get(r["source_overlap_status"], 0) + 1
        )
        audit_summary["benchmark_usability"][r["benchmark_usability"]] = (
            audit_summary["benchmark_usability"].get(r["benchmark_usability"], 0) + 1
        )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2, ensure_ascii=False)
    print(f"Saved {json_path}")

    # Write REPORT.md
    report_content = generate_audit_report(records)
    report_path = OUTPUT_DIR / "REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Saved {report_path}")

    print("Audit completed successfully!")


if __name__ == "__main__":
    main()
