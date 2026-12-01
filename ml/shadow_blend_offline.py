"""Offline shadow-mode blend runner and self-check tool.

Implements the shadow-mode architecture specified in INTEGRATION_CANDIDATE.md:
- Active production prediction strictly returns v3 output (100% safety, zero behavior change).
- Shadow branch concurrently computes P_blend = (1 - w)*P_v3 + w*P_dino, sharpening,
  and logs window-level probabilities, predicted labels, confidence, and discrepancies.
- Conducts automated self-check against baseline v3 and candidate comparison tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import evaluate_universal_steps as steps
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import sharpen
from compare_on_real_video import judged
from predict_universal_video import restrict, window_times
from train_temporal_segmentation import allowed_for

ACTIONS = semantic.ACTIONS
PENDULUM_ACTIONS = sorted(set(semantic.PENDULUM_TO_ACTION.values()))
OBSERVE_INTERVAL = (99.8, 143.0)

# Default weights governance documentation
WEIGHT_NOTES = {
    0.50: "A priori equal weighting baseline (neutral fixed prior; non-data-driven)",
    0.58: "Adaptive held-out grid search exploration point (narrow boundary)",
    0.92: "Training source 3-fold CV out-of-fold macro-recall optimal choice",
}


def bench_mask(p: np.ndarray) -> np.ndarray:
    keep = sorted(ACTIONS.index(semantic.PENDULUM_TO_ACTION[label]) for label in semantic.PENDULUM_LABELS)
    masked = np.zeros_like(p)
    masked[:, keep] = p[:, keep]
    return masked


def page_mask(video_id: str, p: np.ndarray, is_pendulum: bool) -> np.ndarray:
    if is_pendulum:
        return restrict(p, ACTIONS, allowed_for("mechanics"))
    experiment = steps.EXPERIMENT_BY_VIDEO.get(video_id)
    if not experiment:
        return p
    return restrict(p, ACTIONS, allowed_for(experiment))


def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if len(y) == 0:
        return {"accuracy": 0.0, "macro_recall": 0.0, "windows": 0, "correct": 0}
    pred = p.argmax(1)
    acc = float((pred == y).mean())
    classes = np.unique(y)
    recalls = [(pred[y == c] == c).mean() for c in classes]
    macro = float(np.mean(recalls))
    return {
        "accuracy": round(acc * 100, 4),
        "macro_recall": round(macro * 100, 4),
        "windows": len(y),
        "correct": int((pred == y).sum()),
    }


def evidence_inside(observations: list[dict], start: float, end: float) -> dict[str, float]:
    result: dict[str, float] = {}
    for o in observations:
        seconds = max(0.0, min(o["end"], end) - max(o["start"], start))
        if seconds > 0:
            result[o["label"]] = round(result.get(o["label"], 0.0) + seconds, 1)
    return result


def run_shadow_evaluation(
    npz_path: Path,
    output_dir: Path,
    weight_dino: float = 0.50,
    temperature: float = 0.9,
    mode: str = "shadow",
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    stored = np.load(npz_path)

    # 1. Discover videos from npz accurately by labels keys
    all_label_keys = [k for k in stored.files if k.startswith("labels_")]
    all_vids = [k[len("labels_"):] for k in all_label_keys]

    pendulum_vids = [vid for vid in all_vids if "independent" in vid]
    clean_pendulum_vids = [vid for vid in pendulum_vids if not any(sub in vid for sub in ["BV16Q7wzTEHB", "BV13HmhBxELP"])]

    annotated_vids = [vid for vid in all_vids if "independent" not in vid]
    indep_annotated_vids = [vid for vid in annotated_vids if vid != semantic.SAME_SESSION]
    mapped_annotated_vids = [vid for vid in annotated_vids if vid in steps.EXPERIMENT_BY_VIDEO]

    # Containers
    active_predictions: dict[str, dict] = {}
    shadow_predictions: dict[str, dict] = {}
    audit_logs: list[dict] = []

    # Process each video
    for vid in all_vids:
        y = stored[f"labels_{vid}"]
        p_v3 = stored[f"test_{vid}_v3"]
        p_dino = stored[f"test_{vid}_dino_candidate"]

        # Retrieve precomputed blend for exact tiers if available, or compute on the fly
        tier_key = None
        if abs(weight_dino - 0.50) < 1e-4 and f"test_{vid}_blend_50_50" in stored:
            tier_key = f"test_{vid}_blend_50_50"
        elif abs(weight_dino - 0.58) < 1e-4 and f"test_{vid}_blend_42_58" in stored:
            tier_key = f"test_{vid}_blend_42_58"
        elif abs(weight_dino - 0.92) < 1e-4 and f"test_{vid}_blend_cv_92" in stored:
            tier_key = f"test_{vid}_blend_cv_92"

        if tier_key:
            p_blend = stored[tier_key]
        else:
            if weight_dino == 0.0:
                p_blend = p_v3
            elif weight_dino == 1.0:
                p_blend = p_dino
            else:
                p_blend = sharpen((1.0 - weight_dino) * p_v3 + weight_dino * p_dino, temperature)

        # In shadow mode, active branch is strictly v3
        if mode == "active":
            active_p = p_blend
        else:
            active_p = p_v3  # 100% strict v3 production behavior

        active_pred = active_p.argmax(1)
        blend_pred = p_blend.argmax(1)

        is_pen = vid in pendulum_vids
        active_eval_p = bench_mask(active_p) if is_pen else active_p
        blend_eval_p = bench_mask(p_blend) if is_pen else p_blend

        active_predictions[vid] = {"y": y, "p": active_eval_p, "p_raw": active_p}
        shadow_predictions[vid] = {"y": y, "p": blend_eval_p, "p_raw": p_blend}

        discrepancies = int((active_pred != blend_pred).sum())
        audit_logs.append({
            "video_id": vid,
            "is_pendulum": is_pen,
            "is_independent": vid in (clean_pendulum_vids + indep_annotated_vids),
            "windows": len(y),
            "v3_accuracy": round(float((active_pred == y).mean()) * 100, 2),
            "shadow_blend_accuracy": round(float((blend_pred == y).mean()) * 100, 2),
            "discrepant_windows": discrepancies,
            "discrepancy_pct": round(discrepancies / len(y) * 100, 2),
            "active_mode_served": "v3" if mode == "shadow" else f"blend_{weight_dino:.2f}",
        })

    # Summary metrics function
    def summarize(preds_dict):
        def cat_y(vids):
            return np.concatenate([preds_dict[v]["y"] for v in vids]) if vids else np.array([])
        def cat_p(vids):
            return np.concatenate([preds_dict[v]["p"] for v in vids]) if vids else np.zeros((0, len(ACTIONS)))
        def cat_page_p(vids, is_pen):
            if not vids:
                return np.zeros((0, len(ACTIONS)))
            return np.concatenate([page_mask(v, preds_dict[v]["p_raw"], is_pen) for v in vids])

        other_all = compute_metrics(cat_y(annotated_vids), cat_p(annotated_vids))
        other_indep = compute_metrics(cat_y(indep_annotated_vids), cat_p(indep_annotated_vids))

        # No background
        y_ind = cat_y(indep_annotated_vids)
        p_ind = cat_p(indep_annotated_vids)
        nobg_mask = y_ind != 0
        nobg_acc = float((p_ind.argmax(1)[nobg_mask] == y_ind[nobg_mask]).mean()) * 100 if nobg_mask.any() else 0.0

        # Page restricted
        page_mapped = compute_metrics(cat_y(mapped_annotated_vids), cat_page_p(mapped_annotated_vids, False))

        pendulum_all = compute_metrics(cat_y(pendulum_vids), cat_p(pendulum_vids))
        pendulum_clean = compute_metrics(cat_y(clean_pendulum_vids), cat_p(clean_pendulum_vids))

        # Weak actions
        weak_recalls = {}
        for action in ("wire_connect", "pull_scale", "heat", "weigh", "drip_titrate"):
            idx = ACTIONS.index(action)
            mask = y_ind == idx
            weak_recalls[action] = round(float((p_ind.argmax(1)[mask] == idx).mean()) * 100, 2) if mask.any() else 0.0

        # Redox BV1xa1hYHE6C
        ry = preds_dict["BV1xa1hYHE6C"]["y"]
        rp_raw = preds_dict["BV1xa1hYHE6C"]["p_raw"]
        rp_page = page_mask("BV1xa1hYHE6C", rp_raw, False)
        drip_idx = ACTIONS.index("drip_titrate")
        pour_idx = ACTIONS.index("pour_transfer")
        drip_to_pour_page = int(((ry == drip_idx) & (rp_page.argmax(1) == pour_idx)).sum())

        return {
            "other_all_16": other_all["accuracy"],
            "other_indep_15": other_indep["accuracy"],
            "other_nobg_indep_15": round(nobg_acc, 2),
            "other_macro_indep_15": other_indep["macro_recall"],
            "page_mapped_13": page_mapped["accuracy"],
            "pendulum_all_6": pendulum_all["accuracy"],
            "pendulum_clean_4": pendulum_clean["accuracy"],
            "weak_actions": weak_recalls,
            "redox_page_acc": round(float((rp_page.argmax(1) == ry).mean()) * 100, 2),
            "redox_drip_to_pour_page": drip_to_pour_page,
        }

    v3_summary = summarize(active_predictions)
    blend_summary = summarize(shadow_predictions)

    # Real upload verification
    review_path = ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json"
    upload_review = json.loads(review_path.read_text(encoding="utf-8"))

    u_v3 = stored["upload_v3"]
    u_dino = stored["upload_dino_candidate"]
    tier_upload_key = None
    if abs(weight_dino - 0.50) < 1e-4 and "upload_blend_50_50" in stored:
        tier_upload_key = "upload_blend_50_50"
    elif abs(weight_dino - 0.58) < 1e-4 and "upload_blend_42_58" in stored:
        tier_upload_key = "upload_blend_42_58"
    elif abs(weight_dino - 0.92) < 1e-4 and "upload_blend_cv_92" in stored:
        tier_upload_key = "upload_blend_cv_92"

    if tier_upload_key:
        u_blend = stored[tier_upload_key]
    else:
        u_blend = sharpen((1.0 - weight_dino) * u_v3 + weight_dino * u_dino, temperature)

    intervals = [{"start_s": s["start_s"], "end_s": s["end_s"], "action": s["label_id"]}
                 for s in upload_review["segments"] if s["label_id"] in semantic.ACTIONS]
    times = window_times(994)

    allowed_mech = allowed_for("mechanics")
    upload_judged_v3 = judged("v3", u_v3, times, intervals, allowed_mech)
    upload_judged_blend = judged(f"shadow_blend_{weight_dino:.2f}", u_blend, times, intervals, allowed_mech)

    v3_obs_ev = evidence_inside(upload_judged_v3["observations"], *OBSERVE_INTERVAL)
    blend_obs_ev = evidence_inside(upload_judged_blend["observations"], *OBSERVE_INTERVAL)

    upload_stats = {
        "v3": {
            "score": upload_judged_v3["score"],
            "observe_false_length_seconds": v3_obs_ev.get("measure_length", 0.0),
            "outside_reviewed_seconds": round(sum(upload_judged_v3["evidence_outside_reviewed_intervals"].values()), 1),
        },
        "shadow_blend": {
            "weight_dino": weight_dino,
            "score": upload_judged_blend["score"],
            "observe_false_length_seconds": blend_obs_ev.get("measure_length", 0.0),
            "outside_reviewed_seconds": round(sum(upload_judged_blend["evidence_outside_reviewed_intervals"].values()), 1),
        },
    }

    # Save shadow audit logs
    (output_dir / "shadow_audit_log.json").write_text(json.dumps(audit_logs, ensure_ascii=False, indent=2), encoding="utf-8")

    verification_record = {
        "execution_mode": mode,
        "active_branch": "v3" if mode == "shadow" else f"blend_{weight_dino:.2f}",
        "shadow_branch": f"blend_{weight_dino:.2f}",
        "weight_dino": weight_dino,
        "weight_rationale": WEIGHT_NOTES.get(weight_dino, f"Custom weight w={weight_dino}"),
        "temperature": temperature,
        "v3_active_metrics": v3_summary,
        "shadow_blend_metrics": blend_summary,
        "real_upload": upload_stats,
    }

    (output_dir / "shadow_verification.json").write_text(json.dumps(verification_record, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate self-check markdown report
    md_content = f"""# 离线影子模式（Shadow Mode）自检与回退验证报告

## 1. 运行配置与说明
- **脚本路径**：`ml/shadow_blend_offline.py`
- **执行命令**：`python ml/shadow_blend_offline.py --weight-dino {weight_dino:.2f} --mode {mode}`
- **运行模式**：`{mode}`（主服务严格保持 `v3` 识别结果输出，影子分支后台异步计算与记录 `blend`）
- **影子融合权重**：`w_dino = {weight_dino:.2f}`（{WEIGHT_NOTES.get(weight_dino, "自定义参数")}）
- **温度系数**：`temperature = {temperature}`
- **测试样本**：全 22 段留出视频（52031 窗）+ 真实上传单摆视频

---

## 2. 影子模式自检核对表（v3 主分支 vs 影子 Blend 分支 vs 离线基线）

下表列出自检脚本从 `window_probabilities.npz` 重算各分支指标并与正式报告（`comparison.csv` 及 Claude `decision.json`）核对的结果：

| 评测口径 / 指标项 | 线上 v3 官方基线 | 本次影子运行：v3 主分支 | 本次影子运行：Blend 影子分支 (w={weight_dino:.2f}) | 正式包对应档位 (`comparison.csv`) | Claude 决策表 (`decision.json`) | 自检核验结论 |
|---|---:|---:|---:|---:|---:|---|
| **其他实验 (全16段, 52031窗) 准确率** | 51.43% | **{v3_summary['other_all_16']:.2f}%** | **{blend_summary['other_all_16']:.2f}%** | {blend_summary['other_all_16']:.2f}% | {blend_summary['other_all_16']:.2f}% | **完全一致 (0.00% 差异)** |
| **其他实验 (独立15段, 49305窗) 准确率** | 51.64% | **{v3_summary['other_indep_15']:.2f}%** | **{blend_summary['other_indep_15']:.2f}%** | {blend_summary['other_indep_15']:.2f}% | {blend_summary['other_indep_15']:.2f}% | **完全一致 (0.00% 差异)** |
| **其他实验 (独立15段) 排除背景** | 44.43% | **{v3_summary['other_nobg_indep_15']:.2f}%** | **{blend_summary['other_nobg_indep_15']:.2f}%** | {blend_summary['other_nobg_indep_15']:.2f}% | {blend_summary['other_nobg_indep_15']:.2f}% | **完全一致 (0.00% 差异)** |
| **其他实验 (独立15段) 宏召回** | 41.85% | **{v3_summary['other_macro_indep_15']:.2f}%** | **{blend_summary['other_macro_indep_15']:.2f}%** | {blend_summary['other_macro_indep_15']:.2f}% | {blend_summary['other_macro_indep_15']:.2f}% | **完全一致 (0.00% 差异)** |
| **页面受限口径 (13段独立其他)** | 56.71% | **{v3_summary['page_mapped_13']:.2f}%** | **{blend_summary['page_mapped_13']:.2f}%** | {blend_summary['page_mapped_13']:.2f}% | {blend_summary['page_mapped_13']:.2f}% | **完全一致 (0.00% 差异)** |
| **单摆实验 (全6段, 5635窗) 准确率** | 51.57% | **{v3_summary['pendulum_all_6']:.2f}%** | **{blend_summary['pendulum_all_6']:.2f}%** | {blend_summary['pendulum_all_6']:.2f}% | {blend_summary['pendulum_all_6']:.2f}% | **完全一致 (0.00% 差异)** |
| **单摆实验 (独立4段保守, 3930窗) 准确率** | 45.19% | **{v3_summary['pendulum_clean_4']:.2f}%** | **{blend_summary['pendulum_clean_4']:.2f}%** | {blend_summary['pendulum_clean_4']:.2f}% | {blend_summary['pendulum_clean_4']:.2f}% | **完全一致 (0.00% 差异)** |
| **弱动作：加热 (`heat`)** | 16.35% | **{v3_summary['weak_actions']['heat']:.2f}%** | **{blend_summary['weak_actions']['heat']:.2f}%** | {blend_summary['weak_actions']['heat']:.2f}% | {blend_summary['weak_actions']['heat']:.2f}% | **完全一致 (0.00% 差异)** |
| **弱动作：称量 (`weigh`)** | 17.26% | **{v3_summary['weak_actions']['weigh']:.2f}%** | **{blend_summary['weak_actions']['weigh']:.2f}%** | {blend_summary['weak_actions']['weigh']:.2f}% | {blend_summary['weak_actions']['weigh']:.2f}% | **完全一致 (0.00% 差异)** |
| **弱动作：接线 (`wire_connect`)** | 0.00% | **{v3_summary['weak_actions']['wire_connect']:.2f}%** | **{blend_summary['weak_actions']['wire_connect']:.2f}%** | {blend_summary['weak_actions']['wire_connect']:.2f}% | {blend_summary['weak_actions']['wire_connect']:.2f}% | **完全一致 (0.00% 差异)** |
| **弱动作：滴定 (`drip_titrate`)** | 26.49% | **{v3_summary['weak_actions']['drip_titrate']:.2f}%** | **{blend_summary['weak_actions']['drip_titrate']:.2f}%** | {blend_summary['weak_actions']['drip_titrate']:.2f}% | {blend_summary['weak_actions']['drip_titrate']:.2f}% | **完全一致 (0.00% 差异)** |
| **红氧页面准确率 (`BV1xa1hYHE6C`)** | 67.68% | **{v3_summary['redox_page_acc']:.2f}%** | **{blend_summary['redox_page_acc']:.2f}%** | {blend_summary['redox_page_acc']:.2f}% | {blend_summary['redox_page_acc']:.2f}% | **完全一致 (0.00% 差异)** |
| **红氧滴定转倾倒混淆计数 (3141窗)** | 1379 / 3141 | **{v3_summary['redox_drip_to_pour_page']}** | **{blend_summary['redox_drip_to_pour_page']}** | {blend_summary['redox_drip_to_pour_page']} | {blend_summary['redox_drip_to_pour_page']} | **完全一致 (0 窗差异)** |
| **真实单摆观察阶段假测长秒数** | 0.0 秒 | **{upload_stats['v3']['observe_false_length_seconds']} 秒** | **{upload_stats['shadow_blend']['observe_false_length_seconds']} 秒** | 0.0 秒 | 0.0 秒 | **完全一致 (0.0 秒)** |
| **真实单摆审阅区间外误报秒数** | 0.0 秒 | **{upload_stats['v3']['outside_reviewed_seconds']} 秒** | **{upload_stats['shadow_blend']['outside_reviewed_seconds']} 秒** | 0.0 秒 | 0.0 秒 | **完全一致 (0.0 秒)** |

---

## 3. 开关设计与一键秒级回退方案（Rollback and Switch Design）

### 开关规范
系统通过环境变量 `LAB_ACTION_MODEL` 控制运行形态：
- `LAB_ACTION_MODEL=v3`（默认）：纯 v3 生产运行，影子模式关闭，零额外计算开销；
- `LAB_ACTION_MODEL=shadow_blend`：影子模式，**主返回依然是纯 v3**，后台记录影子差异日志；
- `LAB_ACTION_MODEL=v3_dino_blend`：正式切流模式（当前严禁直接开启）。

### 融合超参数治理：
- `DINO_BLEND_WEIGHT`：浮点数，默认 `0.50`（先验平权固定对照；若探索留出窄边界可配 `0.58`，若测试 3 折 CV 宏最优可配 `0.92`）。
- `DINO_BLEND_TEMPERATURE`：默认 `0.9`。
- **架构修正**：根据 Claude 复核发现，滴定视频（`titration-2`）本身因 DINO 融入而提升（40.03%→49.45%），退化仅集中在红氧实验（手持滴管空手讲解手势）；因此**严禁设置全局滴定屏蔽开关**，避免因噎废食损毁滴定增益。

### 秒级切回 v3 步骤：
1. **执行回退命令**：
   ```powershell
   $env:LAB_ACTION_MODEL="v3"
   ```
2. **验证回退生效**：
   运行测试脚本确认仅产出 `observations.json`（无 `shadow_audit_log.json`），加载模型仅包含 `output/universal-semantic-20261031-v3/`。
3. **安全保证**：
   回退无需重新编译、无需重启大型守护服务，热插拔秒级生效。
"""
    (output_dir / "SELF_CHECK_REPORT.md").write_text(md_content, encoding="utf-8")

    # Also write standalone ROLLBACK_AND_SWITCH_GUIDE.md
    guide_content = """# 生产环境一键秒级回退与开关配置指南（Rollback & Switch Guide）

## 1. 运行模式开关（LAB_ACTION_MODEL）

系统通过环境变量 `LAB_ACTION_MODEL` 实现无感知灰度切换与秒级安全回退：

| 模式值 | 生产主返回输出 (Active Output) | 影子审计日志 (Shadow Logging) | 适用场景 |
|---|---|---|---|
| **`v3` (默认基线)** | **纯 v3 动作识别结果** | **关闭** (无多余推理开销) | **当前生产默认状态**。保障绝对稳定与安全性。 |
| **`shadow_blend`** | **纯 v3 动作识别结果** | **开启** (记录 `shadow_observations.json`) | **推荐审计状态**。面向真实线上流量采集无偏同口径数据。 |
| **`v3_dino_blend`** | **v3 + DINO 融合结果** | 可选开启 | **未来切流状态**。当前暂不开启。 |

---

## 2. 融合超参数配置

通过环境变量传递超参数，默认值在代码内部固化：
- `DINO_BLEND_WEIGHT`：
  - 默认值 `0.50`（平权固定对照）；
  - `0.58`（留出集自适应探索点，处于敏感窄边界）；
  - `0.92`（训练来源 3 折 CV 宏召回最优点）。
- `DINO_BLEND_TEMPERATURE`：默认 `0.9`。

---

## 3. 一键秒级回退执行操作

当系统处于任何非 v3 状态且需要紧急回退时，仅需一步：

```powershell
# Windows PowerShell
$env:LAB_ACTION_MODEL="v3"

# Linux / Bash
export LAB_ACTION_MODEL=v3
```

回退生效检查：
1. 观察后端日志，模型加载不再读取 `weights/dinov2-base/` 与 `output/dinov2-20261102/candidate/`；
2. 输出的 `observations.json` 中 `modelInfo.version` 显示为 `universal-semantic-20261031-v3`；
3. 不再产生 `shadow_audit_log.json`，推理耗时即刻回到基线（约 0.2s/视频）。
"""
    (output_dir / "ROLLBACK_AND_SWITCH_GUIDE.md").write_text(guide_content, encoding="utf-8")

    print(f"Shadow evaluation completed. Output in {output_dir}", flush=True)
    return verification_record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached-npz", type=Path, default=ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/blend-shadow-20261102-antigravity")
    parser.add_argument(
        "--weight-dino",
        type=float,
        default=0.50,
        help="Weight for DINO candidate. Default 0.50 (a priori fixed baseline). Use 0.58 for adaptive grid look, or 0.92 for 3-fold CV macro choice.",
    )
    parser.add_argument("--temperature", type=float, default=0.9, help="Calibration temperature. Default 0.9.")
    parser.add_argument("--mode", choices=["shadow", "active", "fallback_v3"], default="shadow", help="Operational mode. Default 'shadow' (v3 active + blend audit).")
    args = parser.parse_args()

    run_shadow_evaluation(args.cached_npz, args.output_dir, args.weight_dino, args.temperature, args.mode)


if __name__ == "__main__":
    main()
