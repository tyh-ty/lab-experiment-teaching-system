"""把目前所有"声称的提升"收口成一张对外统一的准确性结论表。

只读各成员产物（CLI 报告 JSON/CSV、我上一步的复核结果），不重训、不改他人文件。
每行标注：口径、数据集、视频/窗口数、是否含 2 段重复留出视频、是否应用拒识门限、
是否有聚类区间、过拟合/泄漏风险、结论等级（A 对外可引用 / B 仅内部参考 / C 不可用）。

产物：output/accuracy-caliber-dsh-20261102/final-table/{table.json,table.md}
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIBER = ROOT / "output/accuracy-caliber-dsh-20261102/caliber.json"
STEP = ROOT / "output/accuracy-caliber-dsh-20261102/step-metric.json"
CLAUDE = ROOT / "output/accuracy-bottleneck-20261102-claude/report.json"
CODEX_PRIOR = ROOT / "output/codex_accuracy_prior_20261102/report.json"
CODEX_CLEAN = ROOT / "output/codex_accuracy_prior_20261102/clean_oof/report.json"
TUNING = ROOT / "output/accuracy-tuning-20261102-antigravity/tuning_results.json"
DUPS = ROOT / "output/data-quality-20261102-zcode/duplicate-video-pairs.csv"


def pct(x: float) -> float:
    return round(float(x) * 100, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102/final-table")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    caliber = json.loads(CALIBER.read_text(encoding="utf-8"))
    step = json.loads(STEP.read_text(encoding="utf-8"))
    claude = json.loads(CLAUDE.read_text(encoding="utf-8"))["labels"]
    prior = json.loads(CODEX_PRIOR.read_text(encoding="utf-8"))["results"]
    clean = json.loads(CODEX_CLEAN.read_text(encoding="utf-8"))["results"]
    tuning = json.loads(TUNING.read_text(encoding="utf-8"))
    with DUPS.open(encoding="utf-8-sig", newline="") as stream:
        dup_rows = list(csv.DictReader(stream))
    cross = [r for r in dup_rows if r["cross_split"] == "True"]

    base = prior["baseline"]["current_postprocess"]
    route_metrics = caliber["reproduce"]
    boot = caliber["cluster_bootstrap"]
    effective = caliber["effective_units"]

    def window_row(scope: str, after_key: str, before_key: str, videos: int, windows: int,
                   dup: str, claim: str, owner: str, source: str, verdict: str, risk: str,
                   ci: list[float] | None = None) -> dict:
        before = route_metrics[before_key]["v3_recomputed"]["accuracy"]
        after = route_metrics[after_key]["route_recomputed"]["accuracy"]
        return {"claim": claim, "owner": owner, "source": source, "metric": "窗口 top-1（26 类 argmax）",
                "scope": scope, "videos": videos, "windows": windows, "includes_duplicate_heldout": dup,
                "rejection_threshold": "否（全窗口，不拒识）",
                "before_pct": pct(before), "after_pct": pct(after), "delta_pp": round(pct(after) - pct(before), 2),
                "cluster_ci95_pp": ci, "overfit_leakage_risk": risk, "verdict": verdict}

    rows: list[dict] = []
    rows.append({"claim": "线上 v3 基线（单摆 6 段）", "owner": "既有", "source": "blend-audit-20261102-claude/report.json",
                 "metric": "窗口 top-1", "scope": "pendulum_6", "videos": 6, "windows": 5635,
                 "includes_duplicate_heldout": "是（BV16Q7wzTEHB、BV13HmhBxELP）", "rejection_threshold": "否",
                 "before_pct": None, "after_pct": pct(base["pendulum_6"]["accuracy"]), "delta_pp": None,
                 "cluster_ci95_pp": None, "overfit_leakage_risk": "含 2 段与训练同源内容", "verdict": "A"})
    rows.append({"claim": "线上 v3 基线（单摆保守 4 段）", "owner": "既有", "source": "同上", "metric": "窗口 top-1",
                 "scope": "pendulum_4", "videos": 4, "windows": 3930, "includes_duplicate_heldout": "否",
                 "rejection_threshold": "否", "before_pct": None, "after_pct": pct(base["pendulum_4"]["accuracy"]),
                 "delta_pp": None, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "仅 4 个独立单元，区间极宽", "verdict": "A"})
    rows.append({"claim": "线上 v3 基线（其他 15 段）", "owner": "既有", "source": "同上", "metric": "窗口 top-1",
                 "scope": "other_15", "videos": 15, "windows": 49305, "includes_duplicate_heldout": "否",
                 "rejection_threshold": "否", "before_pct": None, "after_pct": pct(base["other_15"]["accuracy"]),
                 "delta_pp": None, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "145 个真值动作段；已被多轮用于选参", "verdict": "A"})
    rows.append({"claim": "线上 v3 基线（页面掩码 13 段）", "owner": "既有", "source": "同上", "metric": "窗口 top-1（按实验掩码）",
                 "scope": "page_13", "videos": 13, "windows": 38431, "includes_duplicate_heldout": "否",
                 "rejection_threshold": "否（但按实验元数据屏蔽不可能类）", "before_pct": None,
                 "after_pct": pct(base["page_13"]["accuracy"]), "delta_pp": None, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "掩码来自实验 ID，不是真值；换映射会变数", "verdict": "A"})

    rows.append(window_row("pendulum_6", "pendulum_6", "pendulum_6", 6, 5635,
                           "是（2 段同源）", "codex 保守路由：单摆 6 段", "codex",
                           "conservative-route-20261102-codex/evaluation/report.json", "B",
                           "提升集中在 6 段中 4 段；2 段同源仍在内；同留出集已被 8 tier+13 比例选过",
                           boot["pendulum_6"]["delta_ci95_pp"]))
    rows.append(window_row("pendulum_4", "pendulum_4", "pendulum_4", 4, 3930,
                           "否", "codex 保守路由：单摆保守 4 段", "codex",
                           "同上", "B", "只有 4 个独立单元，bootstrap 不可靠；3 好 1 坏",
                           boot["pendulum_4"]["delta_ci95_pp"]))
    rows.append(window_row("other_15", "other_15", "other_15", 15, 49305,
                           "否", "codex 保守路由：其他 15 段", "codex", "同上", "B",
                           "只有 3 段变好、12 段差值为 0；CI 下界 0.00；12/15 段无变化",
                           boot["other_15"]["delta_ci95_pp"]))
    rows.append(window_row("other_16", "other_16", "other_16", 16, 52031,
                           "是（含 alum-03 同场）", "codex 保守路由：其他 16 段", "codex", "同上", "C",
                           "含同场次 alum-03，不应作为对外口径", boot["other_16"]["delta_ci95_pp"]))
    rows.append(window_row("page_13", "page_13", "page_13", 13, 38431,
                           "否", "codex 保守路由：页面 13 段", "codex", "同上", "B",
                           "提升 1.19pp < 标注边界偏 2 秒造成的 1.72pp 抖动；3 段变好 10 段不变",
                           boot["page_13"]["delta_ci95_pp"]))

    rows.append({"claim": "codex 保守路由：步骤一致率", "owner": "codex",
                 "source": "conservative-route-20261102-codex/evaluation/report.json + step-metric.json",
                 "metric": "步骤一致率（78 步，62 正 16 负）", "scope": "steps_19", "videos": 19, "windows": 78,
                 "includes_duplicate_heldout": "是（2 段）", "rejection_threshold": "是（门限 0.5，仅作用步骤证据）",
                 "before_pct": pct(59 / 78), "after_pct": pct(64 / 78), "delta_pp": round(pct(64 / 78) - pct(59 / 78), 2),
                 "cluster_ci95_pp": step["bootstrap"]["route_minus_v3"]["delta_agree_ci95_pp"],
                 "overfit_leakage_risk": "同量级提升可仅靠换融合比例得到（13 档步数摆 58–64）",
                 "verdict": "B"})
    rows.append({"claim": "codex 保守路由：步骤平衡准确率", "owner": "codex", "source": "同上一行",
                 "metric": "步骤平衡准确率（真召回/特异度均值）", "scope": "steps_19", "videos": 19, "windows": 78,
                 "includes_duplicate_heldout": "是（2 段）", "rejection_threshold": "是",
                 "before_pct": pct(step["v3_current"]["balanced_accuracy"]),
                 "after_pct": pct(step["conservative_route_codex"]["balanced_accuracy"]),
                 "delta_pp": round(pct(step["conservative_route_codex"]["balanced_accuracy"]) -
                                   pct(step["v3_current"]["balanced_accuracy"]), 2),
                 "cluster_ci95_pp": step["bootstrap"]["route_minus_v3"]["delta_balanced_ci95_pp"],
                 "overfit_leakage_risk": "误检 5→3，是同时改善召回与误检的真改进", "verdict": "B"})

    old, new = clean["old_oof"], clean["clean_oof"]
    rows.append({"claim": "codex alpha=-0.5 先验校正：OOF（原折）", "owner": "codex",
                 "source": "codex_accuracy_prior_20261102/clean_oof/report.json", "metric": "OOF 微平均准确率（宏召回见风险列）",
                 "scope": "train_oof_old_folds", "videos": 74, "windows": 30586,
                 "includes_duplicate_heldout": "否（纯训练来源 OOF）", "rejection_threshold": "否",
                 "before_pct": pct(old["baseline"]["accuracy"]), "after_pct": pct(old["frozen_prior"]["accuracy"]),
                 "delta_pp": round(pct(old["frozen_prior"]["accuracy"]) - pct(old["baseline"]["accuracy"]), 2),
                 "cluster_ci95_pp": None,
                 "overfit_leakage_risk": f"宏召回 {pct(old['baseline']['macro_recall'])}→{pct(old['frozen_prior']['macro_recall'])}（下降）",
                 "verdict": "C"})
    rows.append({"claim": "codex alpha=-0.5 先验校正：OOF（ZCode 两簇重建干净折）", "owner": "codex", "source": "同上",
                 "metric": "OOF 微平均准确率（宏召回见风险列）", "scope": "train_oof_clean_folds", "videos": 74, "windows": 30586,
                 "includes_duplicate_heldout": "否（训练来源已并同源簇）", "rejection_threshold": "否",
                 "before_pct": pct(new["baseline"]["accuracy"]), "after_pct": pct(new["frozen_prior"]["accuracy"]),
                 "delta_pp": round(pct(new["frozen_prior"]["accuracy"]) - pct(new["baseline"]["accuracy"]), 2),
                 "cluster_ci95_pp": None,
                 "overfit_leakage_risk": f"宏召回 {pct(new['baseline']['macro_recall'])}→{pct(new['frozen_prior']['macro_recall'])}；"
                                         f"重建分折只让 OOF 微平均变化 {round(pct(new['baseline']['accuracy'])-pct(old['baseline']['accuracy']),2)}pp，"
                                         "说明折泄漏不是主要误差源",
                 "verdict": "C"})
    corrected = prior["prior_corrected"]["current_postprocess"]
    for scope, name, videos, windows, dup in (
            ("other_15", "其他 15 段", 15, 49305, "否"),
            ("page_13", "页面掩码 13 段", 13, 38431, "否"),
            ("pendulum_6", "单摆 6 段", 6, 5635, "是（含 2 段同源）"),
            ("pendulum_4", "单摆保守 4 段", 4, 3930, "否")):
        base_value = pct(prior["baseline"]["current_postprocess"][scope]["accuracy"])
        rows.append({"claim": f"codex alpha=-0.5 先验校正：留出窗口（{name}）", "owner": "codex",
                     "source": "codex_accuracy_prior_20261102/report.json", "metric": "窗口 top-1", "scope": scope,
                     "videos": videos, "windows": windows, "includes_duplicate_heldout": dup,
                     "rejection_threshold": "否",
                     "before_pct": base_value, "after_pct": pct(corrected[scope]["accuracy"]),
                     "delta_pp": round(pct(corrected[scope]["accuracy"]) - base_value, 2),
                     "cluster_ci95_pp": None,
                     "overfit_leakage_risk": "alpha 已冻结后单次评测；仅单摆小涨，其他两档退化",
                     "verdict": "C"})
    rows.append({"claim": "codex alpha=-0.5 先验校正：留出步骤一致率", "owner": "codex",
                 "source": "codex_accuracy_prior_20261102/REPORT.md",
                 "metric": "步骤一致率（78 步；claude 已选后处理下 61/78）",
                 "scope": "steps_19", "videos": 19, "windows": 78, "includes_duplicate_heldout": "是（2 段）",
                 "rejection_threshold": "是", "before_pct": pct(59 / 78), "after_pct": pct(58 / 78),
                 "delta_pp": round(pct(58 / 78) - pct(59 / 78), 2), "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "漏检/误检 14/5→17/3；在 claude 后处理上 64/78→61/78", "verdict": "C"})

    cv = step["cv_post_claude"]
    v3 = step["v3_current"]
    rows.append({"claim": "claude CV 选后处理：步骤一致率", "owner": "claude",
                 "source": "accuracy-bottleneck-20261102-claude/report.json + step-breakdown.json（我独立重建）",
                 "metric": "步骤一致率（78 步）", "scope": "steps_19", "videos": 19, "windows": 78,
                 "includes_duplicate_heldout": "是（2 段）", "rejection_threshold": "是（门限 0.5→0.4、最短段 2→1 秒、平滑 5→1）",
                 "before_pct": pct(59 / 78), "after_pct": pct(64 / 78), "delta_pp": round(pct(64 / 78) - pct(59 / 78), 2),
                 "cluster_ci95_pp": step["bootstrap"]["cv_post_minus_v3"]["delta_agree_ci95_pp"],
                 "overfit_leakage_risk": "= 找回 9 漏检 − 新增 4 误检；特异度 68.75→43.75；该口径奖励多报。McNemar 精确 p=0.267、配对精确 CI [−3.81, 13.64]pp、视频符号翻转置换 p=0.344",
                 "verdict": "C"})
    rows.append({"claim": "claude CV 选后处理：步骤平衡准确率", "owner": "claude", "source": "同上一行",
                 "metric": "步骤平衡准确率", "scope": "steps_19", "videos": 19, "windows": 78,
                 "includes_duplicate_heldout": "是（2 段）", "rejection_threshold": "是",
                 "before_pct": pct(v3["balanced_accuracy"]), "after_pct": pct(cv["balanced_accuracy"]),
                 "delta_pp": round(pct(cv["balanced_accuracy"]) - pct(v3["balanced_accuracy"]), 2),
                 "cluster_ci95_pp": step["bootstrap"]["cv_post_minus_v3"]["delta_balanced_ci95_pp"],
                 "overfit_leakage_risk": "平衡准确率下降 5.24pp，P(Δ≤0)=0.76，方向为退化", "verdict": "C"})
    rows.append({"claim": "claude CV 选后处理：步骤一致率（排除 2 段同源）", "owner": "claude",
                 "source": "claude report steps_17_videos", "metric": "步骤一致率（68 步）", "scope": "steps_17",
                 "videos": 17, "windows": 68, "includes_duplicate_heldout": "否",
                 "rejection_threshold": "是", "before_pct": pct(51 / 68), "after_pct": pct(55 / 68),
                 "delta_pp": round(pct(55 / 68) - pct(51 / 68), 2), "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "去重后仍 +4 步但误检 4→8；McNemar p=0.388、CI [−5.33, 14.14]pp、置换 p=0.469", "verdict": "C"})
    rows.append({"claim": "claude CV 选后处理：窗口 top-1（应保持不变）", "owner": "claude", "source": "claude report",
                 "metric": "窗口 top-1", "scope": "other_15", "videos": 15, "windows": 49305,
                 "includes_duplicate_heldout": "否", "rejection_threshold": "否",
                 "before_pct": pct(claude["original"]["v3_current"]["other_15"]["accuracy"]),
                 "after_pct": pct(claude["original"]["v3_cv_post"]["other_15"]["accuracy"]),
                 "delta_pp": 0.0, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "后处理只作用于步骤证据，窗口准确率逐位不变（不是模型提升）", "verdict": "C"})
    rows.append({"claim": "claude 修正标签副本（23 处错标）", "owner": "claude", "source": "claude report labels.corrected",
                 "metric": "窗口 top-1", "scope": "other_15/page_13", "videos": 15, "windows": 49305,
                 "includes_duplicate_heldout": "否", "rejection_threshold": "否",
                 "before_pct": pct(claude["original"]["v3_current"]["other_15"]["accuracy"]),
                 "after_pct": pct(claude["corrected"]["v3_current"]["other_15"]["accuracy"]),
                 "delta_pp": round(pct(claude["corrected"]["v3_current"]["other_15"]["accuracy"]) -
                                   pct(claude["original"]["v3_current"]["other_15"]["accuracy"]), 2),
                 "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "全员一起涨、排名不变：这是改标注，不是改模型；冻结 labels_sha256 未变",
                 "verdict": "B"})

    t6 = tuning["test_eval_6_videos"]
    t4 = tuning["test_eval_4_videos_clean"]
    rows.append({"claim": "antigravity 候选（当前部署包）vs 旧安装模型：单摆 6 段全窗口", "owner": "antigravity",
                 "source": "accuracy-tuning-20261102-antigravity/tuning_results.json", "metric": "窗口 top-1",
                 "scope": "pendulum_6", "videos": 6, "windows": 5635, "includes_duplicate_heldout": "是（2 段）",
                 "rejection_threshold": "否",
                 "before_pct": pct(t6["baseline"]["top1_accuracy"]), "after_pct": pct(t6["candidate_default"]["top1_accuracy"]),
                 "delta_pp": round(pct(t6["candidate_default"]["top1_accuracy"]) - pct(t6["baseline"]["top1_accuracy"]), 2),
                 "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "基线是旧安装 ONNX，不是 v3（51.57%），两者不可混比", "verdict": "B"})
    rows.append({"claim": "antigravity 类别差值标定：6 段接收准确率", "owner": "antigravity", "source": "同上",
                 "metric": "接收子集准确率（conditional，拒识后）", "scope": "accepted_6", "videos": 6, "windows": 5635,
                 "includes_duplicate_heldout": "是（2 段）", "rejection_threshold": "是（参考门限 C≥0.75,M≥0.15 → 类特异标定）",
                 "before_pct": pct(t6["candidate_default"]["accepted_accuracy"]),
                 "after_pct": pct(t6["candidate_tuned_class_calibrated"]["accepted_accuracy"]),
                 "delta_pp": round(pct(t6["candidate_tuned_class_calibrated"]["accepted_accuracy"]) -
                                   pct(t6["candidate_default"]["accepted_accuracy"]), 2),
                 "cluster_ci95_pp": None,
                 "overfit_leakage_risk": f"覆盖率 {pct(t6['candidate_default']['coverage'])}→"
                                         f"{pct(t6['candidate_tuned_class_calibrated']['coverage'])}，"
                                         f"误检 290→409：接收准确率随覆盖率变化，相对参考门限是下降",
                 "verdict": "C"})
    rows.append({"claim": "antigravity 类别差值标定：保守 4 段接收准确率", "owner": "antigravity", "source": "同上",
                 "metric": "接收子集准确率（conditional）", "scope": "accepted_4", "videos": 4, "windows": 3930,
                 "includes_duplicate_heldout": "否", "rejection_threshold": "是",
                 "before_pct": pct(t4["candidate_default"]["accepted_accuracy"]),
                 "after_pct": pct(t4["candidate_tuned_class_calibrated"]["accepted_accuracy"]),
                 "delta_pp": round(pct(t4["candidate_tuned_class_calibrated"]["accepted_accuracy"]) -
                                   pct(t4["candidate_default"]["accepted_accuracy"]), 2),
                 "cluster_ci95_pp": None,
                 "overfit_leakage_risk": f"覆盖率 {pct(t4['candidate_default']['coverage'])}→"
                                         f"{pct(t4['candidate_tuned_class_calibrated']['coverage'])}，误检 60→134",
                 "verdict": "C"})

    rows.append({"claim": "antigravity 干净保守 4 段：候选 vs 旧安装模型（全窗口）", "owner": "antigravity",
                 "source": "accuracy-tuning-20261102-antigravity/clean-cluster-audit/clean_tuning_results.json",
                 "metric": "窗口 top-1（全窗口，不拒识）", "scope": "clean_4", "videos": 4, "windows": 3930,
                 "includes_duplicate_heldout": "否（已剔除 2 段同源）", "rejection_threshold": "否",
                 "before_pct": 24.66, "after_pct": 45.52, "delta_pp": 20.86, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "基线是旧安装 action.onnx，不是 v3；45.52% 是 10-31 已发布的候选数，不是本轮提升",
                 "verdict": "B"})
    rows.append({"claim": "antigravity 干净保守 4 段：候选 vs 纯净 v3（全窗口）", "owner": "antigravity",
                 "source": "同上", "metric": "窗口 top-1（全窗口，不拒识）", "scope": "clean_4", "videos": 4,
                 "windows": 3930, "includes_duplicate_heldout": "否", "rejection_threshold": "否",
                 "before_pct": 45.19, "after_pct": 45.52, "delta_pp": 0.33, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "=1789 vs 1776 窗，4 个独立视频；量级等同 0，无法与噪声区分",
                 "verdict": "C"})
    rows.append({"claim": "antigravity 干净 OOF：旧 4 折（跨折同源）→ 按 16 簇重建", "owner": "antigravity",
                 "source": "同上", "metric": "OOF 准确率（训练来源）", "scope": "train_oof_4329", "videos": 22,
                 "windows": 4329, "includes_duplicate_heldout": "否", "rejection_threshold": "否",
                 "before_pct": 78.49, "after_pct": 44.44, "delta_pp": -34.05, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "旧折把同源簇拆到不同折导致 OOF 虚高；修正后 44.44% ≈ 留出 45.52%，"
                                         "说明该候选的真实泛化在 45% 量级。属泄漏修正事实，不是模型变化",
                 "verdict": "A"})
    rows.append({"claim": "第11步：默认常数切换（selection.json selected）后的服务端窗口口径", "owner": "dsh",
                 "source": "accuracy-caliber-dsh-20261102/default-postprocess/report.json",
                 "metric": "窗口 top-1（按服务端平滑 5→1 重算）", "scope": "pendulum_6/4+other_15+page_13",
                 "videos": 22, "windows": 49305, "includes_duplicate_heldout": "单摆 6 段含", "rejection_threshold": "否",
                 "before_pct": 52.83, "after_pct": 51.57, "delta_pp": -1.26, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "四组全部下降：单摆6段 52.83→51.57、4段 46.67→45.19、其他15段 52.53→51.64、"
                                         "页面13段 57.22→56.71；平滑窗口 5→1 是主因。步骤一致率同时 59→64（未平滑窗口数不变）",
                 "verdict": "C"})

    bias_oof = {"top1_before": 44.44, "top1_after": 48.19}
    rows.append({"claim": "antigravity OOF 类别先验偏置（alpha=0.40）× 训练来源 OOF", "owner": "antigravity",
                 "source": "accuracy-tuning-20261102-antigravity/model-improvement/improvement_results.json（我复算过）",
                 "metric": "OOF 全窗口 top-1 / 宏召回", "scope": "train_oof_4329", "videos": 22, "windows": 4329,
                 "includes_duplicate_heldout": "否", "rejection_threshold": "否",
                 "before_pct": bias_oof["top1_before"], "after_pct": bias_oof["top1_after"],
                 "delta_pp": round(bias_oof["top1_after"] - bias_oof["top1_before"], 2), "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "逐类召回（OOF）：静止 −4.6、摆长 +3.55、直径 +5.84、释放 −7.02、"
                                         "观察 +9.29、记录 +0.30；宏召回仅 42.62→43.85，属先验平移",
                 "verdict": "B"})
    rows.append({"claim": "antigravity 偏置 × Candidate（干净 4 段窗口）", "owner": "antigravity",
                 "source": "同上", "metric": "全窗口 top-1（无拒识）", "scope": "clean_4", "videos": 4,
                 "windows": 3930, "includes_duplicate_heldout": "否", "rejection_threshold": "否",
                 "before_pct": 45.52, "after_pct": 56.51, "delta_pp": 10.99, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "留出逐类：静止 52.8→36.7、释放 14.2→3.5、观察 43.9→76.7（+32.8）；"
                                         "同一偏置加在 v3 上是 45.19→56.34（+11.15），所以增益来自偏置不是候选模型；"
                                         "收益幅度随测试视频观察类占比变化（OOF 只 +3.75pp）",
                 "verdict": "C"})
    rows.append({"claim": "antigravity 偏置 × 线上 v3：步骤口径（19 段 78 步）", "owner": "dsh（独立复算）",
                 "source": "accuracy-caliber-dsh-20261102/default-switch-decision/bias-step-effect.json",
                 "metric": "步骤一致率 / 平衡准确率", "scope": "steps_19", "videos": 19, "windows": 78,
                 "includes_duplicate_heldout": "是（2 段）", "rejection_threshold": "是（当前线上 legacy 常数）",
                 "before_pct": 75.64, "after_pct": 78.21, "delta_pp": 2.57, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "59/78→61/78，命中/漏检/误检 48/14/5→49/13/4，单摆 19/30→21/30，"
                                         "平衡准确率 73.08→77.02；但只有 2 个步骤翻转、且是同 78 步的又一看，不显著",
                 "verdict": "B"})

    tier1_path = ROOT / "output/accuracy-caliber-dsh-20261102/tier1-unseen/tier1-eval.json"
    if tier1_path.exists():
        tier1 = json.loads(tier1_path.read_text(encoding="utf-8"))["groups"]
        unseen = tier1["tier1_unseen"]
        ref = tier1["heldout_reference"]
        control = tier1["same_author_control"]["BV1Na4y1i7MT-online-review"]
        unseen_mean = round(sum(v["official"]["accuracy"] for v in unseen.values()) / len(unseen) * 100, 2)
        labelled = sum(v["official"]["windows"] for v in unseen.values())
        correct = sum(round(v["official"]["accuracy"] * v["official"]["windows"]) for v in unseen.values())
        unseen_pooled = round(correct / labelled * 100, 2)
        ref_mean = round(sum(v["official"]["accuracy"] for v in ref.values()) / len(ref) * 100, 2)
        unseen_keyword = round(sum(v["keywords"]["accuracy"] for v in unseen.values()) / len(unseen) * 100, 2)
        rows.append({"claim": "Tier-1 封存未见单摆 3 段：首次评测（official 真值）", "owner": "dsh",
                     "source": "accuracy-caliber-dsh-20261102/tier1-unseen/tier1-eval.json",
                     "metric": "窗口 top-1（0.5 秒切窗、6 类掩码、无拒识）", "scope": "tier1_unseen", "videos": 3,
                     "windows": labelled,
                     "includes_duplicate_heldout": "否（封存未见集）", "rejection_threshold": "否",
                     "before_pct": None, "after_pct": unseen_pooled, "delta_pp": None, "cluster_ci95_pp": None,
                     "overfit_leakage_risk": "逐段 " + "、".join(f"{v['official']['accuracy'] * 100:.2f}%"
                                                               for v in unseen.values())
                     + f"（{correct}/{labelled} 窗合并 = {unseen_pooled}%，逐段不加权均值 {unseen_mean}%）；"
                     + f"同口径 4 段留出参照逐段均值 {ref_mean}%，同作者对照 "
                     + f"{control['official']['accuracy'] * 100:.2f}%；keyword 映射下三段均值 {unseen_keyword}%，排序不变。"
                     + "与 claude 的 v3_reference 逐窗一致（824/222/26.94%）",
                     "verdict": "A"})
        rows.append({"claim": "Tier-1 叠加 OOF 类别先验偏置（alpha=0.40）", "owner": "dsh", "source": "同上",
                     "metric": "窗口 top-1", "scope": "tier1_unseen", "videos": 3,
                     "windows": sum(v["windows"] for v in unseen.values()),
                     "includes_duplicate_heldout": "否", "rejection_threshold": "否", "before_pct": None,
                     "after_pct": round(sum(v["official_with_prior_bias"]["accuracy"] for v in unseen.values())
                                        / len(unseen) * 100, 2), "delta_pp": None, "cluster_ci95_pp": None,
                     "overfit_leakage_risk": "逐段 "
                     + "、".join(f"{v['official']['accuracy'] * 100:.2f}→"
                                f"{v['official_with_prior_bias']['accuracy'] * 100:.2f}%"
                                for v in unseen.values())
                     + "；未见来源上不一致（一段 +11pp、一段 −6.7pp），不能当通用提升",
                     "verdict": "C"})

    claude_tier1 = ROOT / "output/tier1-blind-20261103-claude/report.json"
    if claude_tier1.exists():
        blind = json.loads(claude_tier1.read_text(encoding="utf-8"))["candidates"]
        specs = {
            "dino_cv": ("纯 DINO（不融合）",
                        "换召回：释放召回升到 44.1%，但静止/准备精确率 17%、步骤平衡准确率 77.8→55.6", "C"),
            "E_blend_0.50": ("v3+DINO 0.50",
                             "只多对 14 窗（+1.70pp），3 段里 1 段掉 5–7pp，步骤结果与 v3 相同；留出集 +5.7pp 未复现",
                             "B"),
            "F_blend_0.58": ("v3+DINO 0.58",
                             "只多对 15 窗（+1.82pp），同上；留出集上的增益在新视频上只能算没变坏", "B"),
            "G_v3_dino_vjepa": ("v3+DINO+V-JEPA 三方组合",
                                "留出集最好（52.2%）但 Tier-1 最差（21.6%，BV1nq 仅 8.3%），属对 22 段过拟合", "C"),
        }
        for key, (label, risk, verdict) in specs.items():
            item = blind.get(key)
            if not item:
                continue
            window = item["tier1"]["window"]
            rows.append({"claim": f"Tier-1 盲测：{label}", "owner": "claude（dsh 复核）",
                         "source": "tier1-blind-20261103-claude/report.json",
                         "metric": "窗口 top-1（824 窗，与 v3 同口径）", "scope": "tier1_unseen", "videos": 3,
                         "windows": int(window["windows"]),
                         "includes_duplicate_heldout": "否", "rejection_threshold": "否",
                         "before_pct": 26.94, "after_pct": round(window["accuracy"] * 100, 2),
                         "delta_pp": round(window["accuracy"] * 100 - 26.94, 2), "cluster_ci95_pp": None,
                         "overfit_leakage_risk": risk, "verdict": verdict})

    rows.append({"claim": "codex dropout 0.7→0.5（干净内容簇三折重训）", "owner": "codex",
                 "source": "codex_accuracy_prior_20261102/dropout_candidate_20261103/REPORT.md",
                 "metric": "OOF 微平均准确率（宏召回见风险列）", "scope": "train_oof_clean_folds", "videos": 74,
                 "windows": 30586, "includes_duplicate_heldout": "否（训练来源 OOF）", "rejection_threshold": "否",
                 "before_pct": 31.36, "after_pct": 33.16, "delta_pp": 1.80,
                 "cluster_ci95_pp": [-0.61, 4.59], "overfit_leakage_risk":
                 "宏召回 20.37→19.47（三折均降）；涨分几乎全来自 background 召回 60.40→68.07%，"
                 "摆长 29.67→23.60、释放 30.99→25.15、插针 12.84→0%；64 簇配对 bootstrap 微平均 CI [−0.61,+4.59]",
                 "verdict": "C"})
    rows.append({"claim": "codex 干净 OOF 上的新旧后处理对照", "owner": "codex",
                 "source": "codex_accuracy_prior_20261102/default_postprocess/REPORT.md",
                 "metric": "步骤一致率（252 步）/ 窗口宏召回", "scope": "train_oof_steps", "videos": 74,
                 "windows": 252, "includes_duplicate_heldout": "否", "rejection_threshold": "是（新旧常数）",
                 "before_pct": round(169 / 252 * 100, 2), "after_pct": round(187 / 252 * 100, 2),
                 "delta_pp": round((187 - 169) / 252 * 100, 2), "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "一致率涨但误检 21→36、窗口宏召回 20.68→20.37、平衡准确率总体 69.14→70.52 "
                                         "而三折中两折下降；与我第 10/13 步在留出集上的结论同向",
                 "verdict": "C"})

    rows.append({"claim": "zcode 跨划分重复簇（数据事实，不是准确率）", "owner": "zcode",                 "source": "data-quality-20261102-zcode/duplicate-video-pairs.csv", "metric": "数据完整性",
                 "scope": "split", "videos": 4, "windows": None,
                 "includes_duplicate_heldout": "发现 2 段留出各多 1 个训练同源串",
                 "rejection_threshold": "不适用",
                 "before_pct": None, "after_pct": None, "delta_pp": None, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": f"确认 {len(cross)} 组跨划分重复对；训练来源 67→65 个内容簇", "verdict": "A"})
    rows.append({"claim": "历史 84.27% 开发窗口准确率", "owner": "既有文档",
                 "source": "ml/ACTION_ACCURACY_20261031.md / EXPERIMENT_EVALUATION.md", "metric": "窗口 top-1",
                 "scope": "biochem_13class_dev", "videos": None, "windows": 928,
                 "includes_duplicate_heldout": "开发验证，不是留出", "rejection_threshold": "否",
                 "before_pct": None, "after_pct": 84.27, "delta_pp": None, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "同一候选在已知诊断视频上从 57.36% 掉到 53.58%；不能当当前教学准确率",
                 "verdict": "C"})
    rows.append({"claim": "真实上传视频能否自动评分", "owner": "既有 + claude/codex 复核", "source": "各报告 upload 段",
                 "metric": "是否有可信证据/分数", "scope": "real_upload_1", "videos": 1, "windows": None,
                 "includes_duplicate_heldout": "该视频不在留出集", "rejection_threshold": "是（线上门限）",
                 "before_pct": None, "after_pct": None, "delta_pp": None, "cluster_ci95_pp": None,
                 "overfit_leakage_risk": "v3 无可信证据；claude 标定后 35 分但证据多在复核区间外；codex 校正后无有效分数",
                 "verdict": "—"})

    summary = {
        "levels": {"A": "对外可引用（必须同时给口径+独立单元数）",
                   "B": "仅内部参考（提升集中/CI 含 0/口径受限）",
                   "C": "不可用（口径错误、已否决或方向相反）"},
        "counts": {k: sum(1 for r in rows if r["verdict"] == k) for k in ("A", "B", "C", "—")},
        "effective_units": effective,
        "duplicate_cross_split_pairs": len(cross),
        "rows": rows,
    }
    (args.output / "table.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    legend = ("等级：A 对外可引用（须附口径与独立单元数）；B 仅内部参考；C 不可用/已否决。"
              "聚类区间均为按视频重采样的 95% 区间。")
    lines = ["# 对外统一准确性结论表（第10步，dsh）", "", legend, "",
             "| # | 声称 | 责任人 | 指标 | 数据集/口径 | 视频 | 窗口/步 | 含重复留出 | 拒识 | 前 | 后 | 差 | 视频聚类95%CI | 风险 | 级 |",
             "|---|---|---|---|---|---:|---:|---|---|---:|---:|---:|---|---|---|"]

    def show(row: dict, key: str) -> str:
        value = row.get(key)
        return "" if value is None else str(value)

    for i, r in enumerate(rows, 1):
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            i, r["claim"], r["owner"], r["metric"], r["scope"], show(r, "videos"), show(r, "windows"),
            r["includes_duplicate_heldout"], r["rejection_threshold"], show(r, "before_pct"), show(r, "after_pct"),
            show(r, "delta_pp"), show(r, "cluster_ci95_pp"), r["overfit_leakage_risk"], r["verdict"]))
    lines += ["", "## 有效独立单元", "",
              "| 口径 | 视频 | 窗口 | 真值动作段 | 每个真值段的窗口数 |", "|---|---:|---:|---:|---:|"]
    for scope, item in effective.items():
        lines.append(f"| {scope} | {item['videos']} | {item['windows']} | {item['truth_runs']} | {item['windows_per_run']} |")
    lines += ["", "## 结论等级计数", "", json.dumps(summary["counts"], ensure_ascii=False)]
    (args.output / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("rows", len(rows), "counts", summary["counts"])
    print("wrote", args.output / "table.md")


if __name__ == "__main__":
    main()
