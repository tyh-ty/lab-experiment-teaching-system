"""第 25 步：独立复核 antigravity 第22步的仓库侧评分对账（只读其产物，重新聚合）。

复核内容：
1. 6 段真实视频：按存量的逐步结果重算 时间重合口径 / 步骤存在性口径 的 Hit/Miss/FP/Rej 与总分偏差；
2. 19 段留出集与 17 段去重集：重算三种模型两种口径的一致率；
3. 与我在第17/20步的同口径数值交叉比对（纯 v3 legacy = 59/78；0.58+legacy = 61/78）。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECON = ROOT / "output/lab-scoring-system-20261103-antigravity/step22_scoring_reconciliation"
OUT = ROOT / "output/repo-reconciliation-dsh-20261103"
MY_STEP17 = ROOT / "output/accuracy-caliber-dsh-20261102/scene-postprocess/three-column.json"
MY_STEP20 = ROOT / "output/accuracy-caliber-dsh-20261102/default-path-20261103/report.json"


def tally(rows: list[dict], key: str) -> dict:
    total = {"hit": 0, "miss": 0, "false": 0, "reject": 0, "steps": 0}
    for row in rows:
        block = row.get(key) or {}
        for field in ("hit", "miss", "false", "reject"):
            total[field] += int(block.get(field, 0))
        total["steps"] += int(block.get("steps", 0))
    total["agree"] = total["hit"] + total["reject"]
    total["rate"] = round(total["agree"] / total["steps"], 4) if total["steps"] else None
    return total


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((RECON / "reconciliation_results.json").read_text(encoding="utf-8"))
    videos = data["sixRealVideosReconciliation"]["videos"]
    print("six videos keys:", list(videos[0].keys()))

    models = {}
    for row in videos:
        for key in row:
            if isinstance(row[key], dict) and "temporalVerified" in str(row[key]):
                models.setdefault(key, [])
    print("model blocks found:", models)

    # 逐视频把两种口径汇总
    summary = {}
    for row in videos:
        per_video = {}
        for key, block in row.items():
            if not isinstance(block, dict):
                continue
            for metric in ("temporalVerified", "presenceOnly"):
                if metric in block:
                    per_video.setdefault(key, {})[metric] = block[metric]
            if "scoreGap" in block or "totalScore" in block:
                per_video.setdefault(key, {})["score"] = {k: block[k] for k in ("totalScore", "scoreGap")
                                                          if k in block}
        summary[row.get("videoId") or row.get("video") or "?"] = per_video
    print(json.dumps(summary, ensure_ascii=False)[:1200])

    heldout = data["heldout19VideosReconciliation"]
    mine = {}
    try:
        step17 = json.loads(MY_STEP17.read_text(encoding="utf-8"))["results"]["legacy"]["steps_19"]
        step20 = json.loads(MY_STEP20.read_text(encoding="utf-8"))["steps_by_arm_under_blend"]["legacy"]["steps_19"]
        mine = {"step17_pure_v3_legacy_19": {k: step17[k] for k in ("agree", "steps", "hit", "miss", "false")},
                "step20_blend058_legacy_19": {k: step20[k] for k in ("agree", "steps", "hit", "miss", "false")}}
    except FileNotFoundError:
        pass

    payload = {"six_videos": summary,
               "heldout19": {key: heldout[key] for key in heldout if key != "perVideo19"},
               "per_video_19_keys": sorted(heldout["perVideo19"].keys()),
               "my_reference": mine,
               "note": "只读复核：数值来自 antigravity 的 reconciliation_results.json，未改其文件。"}
    (OUT / "recompute.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"heldout19": payload["heldout19"], "mine": mine}, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
