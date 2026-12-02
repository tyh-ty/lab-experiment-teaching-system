"""Generate strictly blind internal QA audit workbooks from held-out real videos.

Zero GPU, zero model inference, zero leakage of model predictions:
  - Uses ONLY held-out / blind real videos (never training videos) from
    `tools/inventory_qa_video_pool.py` across the 8 Tier-1 & Tier-1-candidate protocols.
  - Emits per-experiment `blind_form.json` (rubric steps with `score: null`, compatible with
    the QA import schema) and human-readable `AUDIT_SHEET.md` + `SUMMARY.md`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "backend", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiment_evaluation import build_protocol  # noqa: E402
from inventory_qa_video_pool import build_inventory  # noqa: E402


def _probe_duration_s(video_path: Path) -> float | None:
    if not video_path.is_file():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return round(frames / fps, 1) if fps > 0 and frames > 0 else None
    finally:
        cap.release()


def _has_existing_scores(form_path: Path) -> bool:
    if not form_path.is_file():
        return False
    try:
        payload = json.loads(form_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for it in payload.get("items", []):
        teacher = it.get("teacher") if isinstance(it, dict) else None
        if not isinstance(teacher, dict):
            continue
        if teacher.get("overallScore") is not None:
            return True
        for st in teacher.get("steps", []):
            if isinstance(st, dict) and st.get("score") is not None:
                return True
    return False


def generate_blind_qa_packs(
    *,
    out_dir: Path = ROOT / "output/qa-blind-batches",
    target_per_experiment: int = 10,
    force_overwrite: bool = False,
) -> dict[str, Any]:
    inv = build_inventory()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for row in inv["rows"]:
        if not row["goldSetRequired"]:
            continue
        exp_id = row["experiment"]
        proto = build_protocol(exp_id)
        holdouts = row.get("holdoutVideos", [])
        chosen = holdouts[: max(1, int(target_per_experiment))]

        items: list[dict[str, Any]] = []
        for idx, h in enumerate(chosen, start=1):
            abs_path = ROOT / h["path"]
            dur = _probe_duration_s(abs_path)
            items.append(
                {
                    "taskId": f"qa_holdout_{exp_id}_{h['videoId']}",
                    "protocolId": exp_id,
                    "videoId": h["videoId"],
                    "videoPath": str(abs_path),
                    "relativePath": h["path"],
                    "holdoutSource": h["bucket"],
                    "durationSeconds": dur,
                    "blindForm": True,
                    "teacher": {
                        "protocolId": exp_id,
                        "overallScore": None,
                        "steps": [
                            {
                                "id": step["id"],
                                "name": step["name"],
                                "maxScore": step["maxScore"],
                                "score": None,
                                "notes": "",
                            }
                            for step in proto["steps"]
                        ],
                    },
                }
            )

        exp_dir = out_dir / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        form_path = exp_dir / "blind_form.json"
        if not force_overwrite and _has_existing_scores(form_path):
            raise ValueError(
                f"Refusing to overwrite filled blind form {form_path}; use a new --out-dir or pass --force-overwrite"
            )
        form_payload = {
            "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "protocolId": exp_id,
            "experimentName": proto["name"],
            "blindForm": True,
            "targetCount": target_per_experiment,
            "availableHoldoutCount": len(holdouts),
            "additionalVideosNeeded": max(0, target_per_experiment - len(holdouts)),
            "items": items,
        }
        form_path.write_text(
            json.dumps(form_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Human-readable audit workbook
        md_lines = [
            f"# 内部 QA 盲标评分表 — {proto['name']} (`{exp_id}`)",
            "",
            f"- **协议版本**：`{proto['version']}` | **模型等级**：`{row['tier']}` | **目标样本量**：`{target_per_experiment}` 条",
            f"- **已备齐严格留出真实视频**：**{len(items)} / {target_per_experiment}**（尚需新拍/外采：`{max(0, target_per_experiment - len(holdouts))}` 条）",
            "- **盲标要求**：本表不包含任何模型预测分数或风险提示；请观看原始视频后按下方量规独立填写 `blind_form.json` 中各步骤 `score`。",
            "",
            "## 评分量规",
            "",
            "| 步骤 ID | 步骤名称 | 满分 | 核查提示 |",
            "| :--- | :--- | ---: | :--- |",
        ]
        for step in proto["steps"]:
            checks = "；".join(step.get("qualityChecks") or [])
            md_lines.append(f"| `{step['id']}` | {step['name']} | {step['maxScore']} | {checks} |")

        md_lines += [
            "",
            "## 待盲标留出视频清单",
            "",
            "| # | 视频 ID | 来源切分 | 时长(s) | 路径 |",
            "| ---: | :--- | :--- | ---: | :--- |",
        ]
        for idx, it in enumerate(items, start=1):
            dur_s = f"{it['durationSeconds']:.1f}" if it["durationSeconds"] is not None else "—"
            md_lines.append(
                f"| {idx} | `{it['videoId']}` | `{it['holdoutSource']}` | {dur_s} | `{it['relativePath']}` |"
            )
        md_lines.append("")
        (exp_dir / "AUDIT_SHEET.md").write_text("\n".join(md_lines), encoding="utf-8")

        summary_rows.append(
            {
                "experiment": exp_id,
                "name": proto["name"],
                "tier": row["tier"],
                "availableHoldout": len(holdouts),
                "packedInForm": len(items),
                "additionalVideosNeeded": max(0, target_per_experiment - len(holdouts)),
                "readyFor10VideoAudit": len(holdouts) >= target_per_experiment,
            }
        )

    summary_lines = [
        "# 8 大核心实验首批内部 QA 盲标工作包总览",
        "",
        f"- **生成时间**：`{time.strftime('%Y-%m-%dT%H:%M:%S%z')}`",
        "- **防泄漏保证**：全部视频仅取自 `confirm_v2`、`wave1/2/3 blind`、`independent-five`、`blind-test` 或 `independent/ood` 留出切分，零训练集视频混入，零模型预测分暴露。",
        "",
        "| 实验 ID | 实验名称 | 等级 | 本地留出真实视频 | 已装入盲标表 | 距 10 条门禁缺口 | 状态 |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :---: |",
    ]
    for sr in summary_rows:
        st = "**可立即盲标**" if sr["readyFor10VideoAudit"] else f"待补采 {sr['additionalVideosNeeded']} 条"
        summary_lines.append(
            f"| `{sr['experiment']}` | {sr['name']} | `{sr['tier']}` | "
            f"{sr['availableHoldout']} | {sr['packedInForm']} | {sr['additionalVideosNeeded']} | {st} |"
        )
    summary_lines.append("")
    (out_dir / "SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")

    return {"generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "outDir": str(out_dir), "experiments": summary_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/qa-blind-batches")
    ap.add_argument("--target", type=int, default=10)
    ap.add_argument("--force-overwrite", action="store_true", help="Allow overwriting filled blind_form.json files")
    args = ap.parse_args()
    res = generate_blind_qa_packs(
        out_dir=args.out_dir,
        target_per_experiment=args.target,
        force_overwrite=args.force_overwrite,
    )
    print((args.out_dir / "SUMMARY.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
