"""独立复核"步骤一致率"这个口径：平凡基线、平衡准确率、按视频聚类的不确定性。

只读既有产物：
- output/blend-audit-20261102-claude/report.json 的 v3 逐步 truth/detected（19 段 78 步）
- output/accuracy-bottleneck-20261102-claude/step-breakdown.json 的 changed_steps（当前常数 -> CV 选参）
- output/conservative-route-20261102-codex/evaluation/report.json 的 step_results（保守路由）

不训练、不改他人文件；产物写 output/accuracy-caliber-dsh-20261102/。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_REPORT = ROOT / "output/blend-audit-20261102-claude/report.json"
CHANGES = ROOT / "output/accuracy-bottleneck-20261102-claude/step-breakdown.json"
CLAUDE_REPORT = ROOT / "output/accuracy-bottleneck-20261102-claude/report.json"
ROUTE_REPORT = ROOT / "output/conservative-route-20261102-codex/evaluation/report.json"
REPS = 4000
SEED = 20261102


def counts(steps: list[dict]) -> dict:
    hit = sum(1 for s in steps if s["truth"] and s["detected"])
    miss = sum(1 for s in steps if s["truth"] and not s["detected"])
    false = sum(1 for s in steps if not s["truth"] and s["detected"])
    reject = sum(1 for s in steps if not s["truth"] and not s["detected"])
    return {"hit": hit, "miss": miss, "false": false, "reject": reject,
            "positives": hit + miss, "negatives": false + reject,
            "agree": hit + reject, "total": hit + miss + false + reject}


def summarize(c: dict) -> dict:
    return {"agree": c["agree"], "total": c["total"], "accuracy": round(c["agree"] / c["total"], 4),
            "recall_true": round(c["hit"] / max(c["positives"], 1), 4),
            "specificity": round(c["reject"] / max(c["negatives"], 1), 4),
            "balanced_accuracy": round(0.5 * (c["hit"] / max(c["positives"], 1) + c["reject"] / max(c["negatives"], 1)), 4),
            "always_detect_accuracy": round(c["positives"] / c["total"], 4),
            "never_detect_accuracy": round(c["negatives"] / c["total"], 4),
            "positives": c["positives"], "negatives": c["negatives"],
            "hit": c["hit"], "miss": c["miss"], "false": c["false"], "reject": c["reject"]}


def bootstrap(cands: dict[str, dict[str, dict]], ref: str) -> dict:
    names = sorted(cands[ref])
    rng = np.random.default_rng(SEED)
    out = {}
    for arm in cands:
        if arm == ref:
            continue
        agree, bal = [], []
        for _ in range(REPS):
            pick = rng.integers(0, len(names), len(names))
            a = {k: sum(cands[ref][names[i]][k] for i in pick) for k in ("agree", "total", "hit", "positives", "reject", "negatives")}
            b = {k: sum(cands[arm][names[i]][k] for i in pick) for k in a}
            agree.append((b["agree"] - a["agree"]) / a["total"] * 100)
            bal.append(0.5 * (b["hit"] / b["positives"] + b["reject"] / b["negatives"]) * 100
                       - 0.5 * (a["hit"] / a["positives"] + a["reject"] / a["negatives"]) * 100)
        agree, bal = np.asarray(agree), np.asarray(bal)
        out[f"{arm}_minus_{ref}"] = {
            "delta_agree_pp_mean": round(float(agree.mean()), 3),
            "delta_agree_ci95_pp": [round(float(np.percentile(agree, 2.5)), 3), round(float(np.percentile(agree, 97.5)), 3)],
            "p_le_0": round(float((agree <= 0).mean()), 4),
            "delta_balanced_pp_mean": round(float(bal.mean()), 3),
            "delta_balanced_ci95_pp": [round(float(np.percentile(bal, 2.5)), 3), round(float(np.percentile(bal, 97.5)), 3)],
            "p_balanced_le_0": round(float((bal <= 0).mean()), 4)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    base = json.loads(BASE_REPORT.read_text(encoding="utf-8"))["v3"]["rows"]
    claude = json.loads(CLAUDE_REPORT.read_text(encoding="utf-8"))
    changes = json.loads(CHANGES.read_text(encoding="utf-8"))
    route = {row["video"]: row for row in json.loads(ROUTE_REPORT.read_text(encoding="utf-8"))["step_results"]}

    per_video_base = {name: counts(row["steps"]) for name, row in base.items() if name in route}
    total_base = {k: sum(c[k] for c in per_video_base.values()) for k in ("hit", "miss", "false", "reject", "agree", "total", "positives", "negatives")}
    per_video_route = {name: counts(row["steps"]) for name, row in route.items() if name in per_video_base}
    total_route = {k: sum(c[k] for c in per_video_route.values()) for k in total_base}

    # 由 changed_steps 推 CV 选参后的逐视频命中/漏检/误检（不需要匹配步骤名）
    delta = {name: {"hit": 0, "miss": 0, "false": 0, "reject": 0} for name in per_video_base}
    for row in changes["changed_steps"]:
        name = row["video"]
        if name not in delta:
            raise ValueError(f"changed step on unknown video {name}")
        before, after, truth = bool(row["current"]), bool(row["cv_post"]), bool(row["truth"])
        if before == after:
            continue
        for flag, sign in ((before, -1), (after, +1)):
            if truth and flag:
                delta[name]["hit"] += sign
            elif truth and not flag:
                delta[name]["miss"] += sign
            elif not truth and flag:
                delta[name]["false"] += sign
            else:
                delta[name]["reject"] += sign
    per_video_cv = {}
    for name, c in per_video_base.items():
        d = delta[name]
        per_video_cv[name] = {k: c[k] + d[k] for k in ("hit", "miss", "false", "reject")}
        per_video_cv[name]["positives"] = per_video_cv[name]["hit"] + per_video_cv[name]["miss"]
        per_video_cv[name]["negatives"] = per_video_cv[name]["false"] + per_video_cv[name]["reject"]
        per_video_cv[name]["agree"] = per_video_cv[name]["hit"] + per_video_cv[name]["reject"]
        per_video_cv[name]["total"] = sum(per_video_cv[name][k] for k in ("hit", "miss", "false", "reject"))
    total_cv = {k: sum(c[k] for c in per_video_cv.values()) for k in total_base}

    claim = claude["labels"]["original"]
    check = {
        "v3_current_matches_report": total_base["agree"] == claim["v3_current"]["steps_19_videos"]["agree"] == 59,
        "cv_post_matches_report": total_cv["agree"] == claim["v3_cv_post"]["steps_19_videos"]["agree"] == 64,
        "cv_post_hit_miss_false_match": (total_cv["hit"], total_cv["miss"], total_cv["false"]) ==
                                        (claim["v3_cv_post"]["steps_19_videos"]["hit"],
                                         claim["v3_cv_post"]["steps_19_videos"]["miss"],
                                         claim["v3_cv_post"]["steps_19_videos"]["false"]),
    }
    trade = {name: {k: delta[name][k] for k in ("hit", "miss", "false", "reject")}
             for name in sorted(delta) if any(delta[name].values())}

    summary = {
        "v3_current": summarize(total_base),
        "cv_post_claude": summarize(total_cv),
        "conservative_route_codex": summarize(total_route),
        "changed_steps": len(changes["changed_steps"]),
        "changed_steps_by_video": trade,
        "changed_steps_affecting_videos": len(trade),
        "cv_post_tradeoff": {
            "recovered_misses": total_cv["hit"] - total_base["hit"],
            "new_misses": total_cv["miss"] - total_base["miss"],
            "new_false_alarms": total_cv["false"] - total_base["false"],
            "net_agreement_steps": total_cv["agree"] - total_base["agree"],
            "note": "净一致率 +5 步 = 找回 9 个漏检 - 新增 4 个误检；同时误检总数 5->9，"
                    "平衡准确率下降即该口径下的实际退化。",
        },
        "claude_reported": {"v3_current": claim["v3_current"]["steps_19_videos"],
                            "v3_cv_post": claim["v3_cv_post"]["steps_19_videos"],
                            "steps_17_videos": {"v3_current": claim["v3_current"]["steps_17_videos"],
                                                "v3_cv_post": claim["v3_cv_post"]["steps_17_videos"]}},
        "labels_corrected_variant_same_steps": claude["labels"]["corrected"]["v3_cv_post"]["steps_19_videos"] ==
                                               claude["labels"]["original"]["v3_cv_post"]["steps_19_videos"],
        "bootstrap": bootstrap({"v3": per_video_base, "cv_post": per_video_cv, "route": per_video_route}, "v3"),
        "check": check,
    }
    (args.output / "step-metric.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for arm in ("v3_current", "cv_post_claude", "conservative_route_codex"):
        print(arm, summary[arm])
    print("tradeoff", summary["cv_post_tradeoff"])
    print("changed steps", summary["changed_steps"], "on", summary["changed_steps_affecting_videos"], "videos")
    print("check", check)
    print("bootstrap", json.dumps(summary["bootstrap"], ensure_ascii=False))


if __name__ == "__main__":
    main()
