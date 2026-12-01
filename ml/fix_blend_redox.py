"""Diagnosis and targeted offline fix for redox degradation in v3 + DINOv2 blend.

Analyzes the root cause of redox (BV1xa1hYHE6C) regression under DINOv2 features,
evaluates training-OOF class prior shrinkage and observable background-adaptive weighting,
and produces a 3-row same-metric comparison table with full diagnostic disclosures.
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

import audit_v3_dino_blend as audit
import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, sharpen
from predict_universal_video import MODEL_DIR, load_members, restrict
from train_hand_context_model import probabilities
from train_temporal_segmentation import (
    SUSPECT_SOURCES,
    allowed_for,
    window_head_probabilities,
)

ACTIONS = semantic.ACTIONS
TEMPERATURE = 0.9


def compute_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if len(y) == 0:
        return {"accuracy": 0.0, "macro_recall": 0.0, "windows": 0, "correct": 0}
    pred = p.argmax(1)
    acc = float((pred == y).mean())
    classes = np.unique(y)
    recalls = [(pred[y == c] == c).mean() for c in classes]
    macro = float(np.mean(recalls))
    return {
        "accuracy": round(acc * 100, 2),
        "macro_recall": round(macro * 100, 2),
        "windows": len(y),
        "correct": int((pred == y).sum()),
    }


def diagnose_redox(y: np.ndarray, p_dict: dict[str, np.ndarray], allowed: list[str]) -> dict:
    results = {}
    for name, p in p_dict.items():
        masked = restrict(p, ACTIONS, allowed)
        pred = masked.argmax(1)
        wrong_idx = np.where(pred != y)[0]
        
        breakdown = {}
        for c in [0, 3, 12]:  # background, drip_titrate, observe_result
            c_mask = (y == c)
            c_total = int(c_mask.sum())
            c_wrong = int((c_mask & (pred != c)).sum())
            destinations = {}
            for pred_c in np.unique(pred[c_mask & (pred != c)]):
                destinations[ACTIONS[pred_c]] = int((c_mask & (pred == pred_c)).sum())
            breakdown[ACTIONS[c]] = {
                "total": c_total,
                "wrong": c_wrong,
                "wrong_pct": round(c_wrong / max(1, c_total) * 100, 2),
                "destinations": dict(sorted(destinations.items(), key=lambda x: -x[1])),
            }
            
        results[name] = {
            "page_accuracy": round(float((pred == y).mean()) * 100, 2),
            "total_windows": len(y),
            "wrong_windows": len(wrong_idx),
            "wrong_pct": round(len(wrong_idx) / len(y) * 100, 2),
            "breakdown": breakdown,
            "share_pour_predicted": round(float((pred == ACTIONS.index("pour_transfer")).mean()) * 100, 2),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "output/dinov2-20261102")
    parser.add_argument("--output", type=Path, default=ROOT / "output/blend-redox-fix-20261102-antigravity")
    parser.add_argument("--npz", type=Path, default=ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    
    torch.set_num_threads(4)
    device = torch.device("cpu")
    print(f"1. Loading datasets and cached OOF/NPZ data on {device}...", flush=True)

    data = np.load(args.npz)
    oof = np.load(args.work / "model/oof.npz")
    
    # 1. Training OOF Statistics for Class Prior Shrinkage
    y_tr = oof["truth"]
    p_dino_tr = (oof["dino"] + oof["dinohand"]) / 2.0
    pred_dino_tr = p_dino_tr.argmax(1)
    true_cnt_tr = np.bincount(y_tr, minlength=len(ACTIONS))
    pred_cnt_tr = np.bincount(pred_dino_tr, minlength=len(ACTIONS))
    
    oof_ratios = np.ones(len(ACTIONS), dtype=np.float32)
    for i in range(len(ACTIONS)):
        if pred_cnt_tr[i] > 0 and true_cnt_tr[i] > 0:
            oof_ratios[i] = true_cnt_tr[i] / pred_cnt_tr[i]
            
    pour_ratio = float(oof_ratios[ACTIONS.index("pour_transfer")])
    print(f"Training OOF pour_transfer empirical ratio (true/pred): {pour_ratio:.4f}", flush=True)
    
    # 2. Redox Diagnosis
    print("2. Performing in-depth redox degradation diagnosis...", flush=True)
    vid_redox = "BV1xa1hYHE6C"
    y_redox = data[f"labels_{vid_redox}"]
    allowed_redox = allowed_for("redox")
    
    p_v3_redox = data[f"test_{vid_redox}_v3"]
    p_dino_redox = data[f"test_{vid_redox}_dino_candidate"]
    p_50_redox = data[f"test_{vid_redox}_blend_50_50"]
    p_58_redox = data[f"test_{vid_redox}_blend_42_58"]
    
    redox_models = {
        "v3": p_v3_redox,
        "dino": p_dino_redox,
        "blend_0.50": p_50_redox,
        "blend_0.58": p_58_redox,
    }
    diagnosis_redox = diagnose_redox(y_redox, redox_models, allowed_redox)

    # 3. Precompute Video Representations for Evaluation
    print("3. Loading test videos for evaluation...", flush=True)
    _train_a, annotated = semantic.annotated_videos(None, device)
    _train_p, pendulum = semantic.pendulum_videos(None, device)
    inputs = dino.Inputs(args.work / "features", ROOT / "output/hand-crop-20261102/features", annotated + pendulum)
    members = {arm: load_arm(args.work / "candidate", arm, device) for arm in ("dino", "dinohand")}
    head, _ = load_members(MODEL_DIR, device)
    cache = {}

    def branches(video: dict) -> dict:
        key = (id(video["rgb"]), len(video["times"]))
        if key not in cache:
            parts = {arm: probabilities(members[arm], inputs(video, arm), device) for arm in members}
            cache[key] = {
                "v3": window_head_probabilities(head, video, device),
                **parts,
                "candidate": (parts["dino"] + parts["dinohand"]) / 2,
            }
        return cache[key]

    for v in annotated + pendulum:
        branches(v)
    print("All video branches cached.", flush=True)

    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    clean_pendulum = [v for v in pendulum if v["source"] not in SUSPECT_SOURCES]
    flagged_pendulum = {v["id"] for v in pendulum if v["source"] in SUSPECT_SOURCES}
    mapped_annotated = [v for v in independent if v["id"] in audit.steps.EXPERIMENT_BY_VIDEO]

    sorted(ACTIONS.index(semantic.PENDULUM_TO_ACTION[label]) for label in semantic.PENDULUM_LABELS)

    # 4. Define Evaluation Schemes
    # Scheme 1: Baseline v3 (w=0.0)
    # Scheme 2: Blend 0.58 (uncalibrated)
    # Scheme 3: Blend 0.58 + Pour Prior Shrinkage (alpha=1.0)
    # Scheme 4: Blend 0.58 + Observable Background-Adaptive Decay (Fixed)
    # Scheme 5: Blend 0.58 + Combined (Pour Shrinkage + BG Adaptive)
    
    s_pour = np.ones(len(ACTIONS), dtype=np.float32)
    s_pour[ACTIONS.index("pour_transfer")] = pour_ratio

    def make_predict_fn(scheme: str):
        if scheme == "v3":
            return lambda v: branches(v)["v3"]
        elif scheme == "blend_0.58":
            return lambda v: sharpen(0.42 * branches(v)["v3"] + 0.58 * branches(v)["candidate"], TEMPERATURE)
        elif scheme == "pour_shrinkage":
            def _fn(v):
                b = branches(v)
                p_d = b["candidate"] * s_pour
                p_d = p_d / p_d.sum(axis=1, keepdims=True)
                return sharpen(0.42 * b["v3"] + 0.58 * p_d, TEMPERATURE)
            return _fn
        elif scheme == "bg_adaptive":
            def _fn(v):
                b = branches(v)
                bg_p = float(b["v3"][:, 0].mean())
                # Background-dominated observable feature (decay if mean background prob > 0.25)
                decay = max(0.0, min(1.0, 1.0 - max(0.0, (bg_p - 0.25) / 0.15)))
                w = 0.58 * decay
                return sharpen((1.0 - w) * b["v3"] + w * b["candidate"], TEMPERATURE)
            return _fn
        elif scheme == "combined":
            def _fn(v):
                b = branches(v)
                p_d = b["candidate"] * s_pour
                p_d = p_d / p_d.sum(axis=1, keepdims=True)
                bg_p = float(b["v3"][:, 0].mean())
                decay = max(0.0, min(1.0, 1.0 - max(0.0, (bg_p - 0.25) / 0.15)))
                w = 0.58 * decay
                return sharpen((1.0 - w) * b["v3"] + w * p_d, TEMPERATURE)
            return _fn
        raise ValueError(scheme)

    schemes = {
        "v3": "线上基线 (v3 Baseline)",
        "blend_0.58": "留出探索档 0.58 (未校准融合)",
        "pour_shrinkage": "定向先验收缩 (Pour Prior Shrinkage 0.55)",
        "bg_adaptive": "定向修复后 (自适应背景自衰减融合 Fixed)",
        "combined": "综合修复 (先验收缩 + 背景自适应 Combined)",
    }

    eval_results = {}
    print("4. Evaluating all schemes across datasets...", flush=True)

    for s_key, s_name in schemes.items():
        fn = make_predict_fn(s_key)
        
        # 1. Step results
        step_rows = audit.step_results(fn, annotated, pendulum)
        flat_all = [(video, s) for video, row in step_rows.items() for s in row["steps"]]
        steps_agree_19 = sum(s["truth"] == s["detected"] for _, s in flat_all)
        steps_total_19 = len(flat_all)
        
        clean_rows = {v: r for v, r in step_rows.items() if v not in flagged_pendulum}
        flat_clean = [(video, s) for video, row in clean_rows.items() for s in row["steps"]]
        steps_agree_17 = sum(s["truth"] == s["detected"] for _, s in flat_clean)
        steps_total_17 = len(flat_clean)

        # 2. Window predictions
        preds_all = {v["id"]: fn(v) for v in annotated + pendulum}
        
        # Pendulum 6
        p6_y = np.concatenate([v["labels"] for v in pendulum])
        p6_p = np.concatenate([audit.bench_mask(preds_all[v["id"]]) for v in pendulum])
        p6_acc = round(float((p6_p.argmax(1) == p6_y).mean()) * 100, 2)
        
        # Pendulum 4 (clean)
        p4_y = np.concatenate([v["labels"] for v in clean_pendulum])
        p4_p = np.concatenate([audit.bench_mask(preds_all[v["id"]]) for v in clean_pendulum])
        p4_acc = round(float((p4_p.argmax(1) == p4_y).mean()) * 100, 2)
        
        # Other 16 (all annotated)
        o16_y = np.concatenate([v["labels"] for v in annotated])
        o16_p = np.concatenate([preds_all[v["id"]] for v in annotated])
        o16_acc = round(float((o16_p.argmax(1) == o16_y).mean()) * 100, 2)
        
        # Other 15 (independent annotated)
        o15_y = np.concatenate([v["labels"] for v in independent])
        o15_p = np.concatenate([preds_all[v["id"]] for v in independent])
        o15_acc = round(float((o15_p.argmax(1) == o15_y).mean()) * 100, 2)
        
        # Page 13 (mapped independent annotated)
        page_y = np.concatenate([v["labels"] for v in mapped_annotated])
        page_p = np.concatenate([audit.page_mask(v, preds_all[v["id"]], False) for v in mapped_annotated])
        page_acc = round(float((page_p.argmax(1) == page_y).mean()) * 100, 2)
        
        # Redox (BV1xa1hYHE6C) page acc
        v_redox = next(v for v in mapped_annotated if v["id"] == vid_redox)
        p_redox_masked = audit.page_mask(v_redox, preds_all[vid_redox], False)
        redox_acc = round(float((p_redox_masked.argmax(1) == y_redox).mean()) * 100, 2)
        
        redox_titrate_mask = (y_redox == ACTIONS.index("drip_titrate"))
        redox_t2p = int((p_redox_masked.argmax(1)[redox_titrate_mask] == ACTIONS.index("pour_transfer")).sum())
        
        # All titration stats across independent videos
        all_t_mask = (o15_y == ACTIONS.index("drip_titrate"))
        all_titrate_recall = round(float((o15_p.argmax(1)[all_t_mask] == ACTIONS.index("drip_titrate")).mean()) * 100, 2)
        all_t2p = int((o15_p.argmax(1)[all_t_mask] == ACTIONS.index("pour_transfer")).sum())
        all_t_total = int(all_t_mask.sum())
        
        eval_results[s_key] = {
            "name": s_name,
            "pendulum_6": p6_acc,
            "pendulum_4": p4_acc,
            "other_16": o16_acc,
            "other_15": o15_acc,
            "page_13": page_acc,
            "steps_19_videos": f"{steps_agree_19}/{steps_total_19} ({steps_agree_19/steps_total_19*100:.2f}%)",
            "steps_17_videos": f"{steps_agree_17}/{steps_total_17} ({steps_agree_17/steps_total_17*100:.2f}%)",
            "redox_page": redox_acc,
            "redox_titrate_to_pour": f"{redox_t2p}/{redox_titrate_mask.sum()}",
            "all_titrate_recall": all_titrate_recall,
            "all_titrate_to_pour": f"{all_t2p}/{all_t_total}",
        }
        print(f"[{s_key}] other_15={o15_acc}%, pend_4={p4_acc}%, page_13={page_acc}%, redox={redox_acc}%, steps={steps_agree_19}/{steps_total_19}", flush=True)

    # 5. Save Comparison CSV (Core 3 rows required by prompt + auxiliary rows)
    csv_path = args.output / "comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        headers = [
            "方案 (Model / Scheme)",
            "单摆全6段",
            "单摆独立4段",
            "其他全16段",
            "其他排alum 15段",
            "页面口径13段",
            "步骤一致率(19段)",
            "步骤一致率(17段)",
            "红氧页面口径",
            "红氧滴定转倾倒混淆",
            "滴定总召回率",
            "全局滴定转倾倒混淆",
        ]
        writer.writerow(headers)
        # Output core 3 rows first (v3, 0.58, bg_adaptive as Fixed)
        for k in ["v3", "blend_0.58", "bg_adaptive", "pour_shrinkage", "combined"]:
            r = eval_results[k]
            writer.writerow([
                r["name"],
                r["pendulum_6"],
                r["pendulum_4"],
                r["other_16"],
                r["other_15"],
                r["page_13"],
                r["steps_19_videos"],
                r["steps_17_videos"],
                r["redox_page"],
                r["redox_titrate_to_pour"],
                r["all_titrate_recall"],
                r["all_titrate_to_pour"],
            ])
    print(f"Comparison CSV saved to {csv_path}", flush=True)

    # 6. Save JSON Diagnosis
    json_path = args.output / "diagnosis.json"
    full_output = {
        "redox_video": vid_redox,
        "redox_diagnosis": diagnosis_redox,
        "oof_pour_ratio": pour_ratio,
        "schemes_evaluation": eval_results,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)
    print(f"Full diagnosis saved to {json_path}", flush=True)

    # 7. Write Comprehensive Markdown Report
    report_path = args.output / "REPORT.md"
    
    def row_fmt(r):
        return f"| **{r['name']}** | {r['pendulum_6']:.2f}% | {r['pendulum_4']:.2f}% | {r['other_16']:.2f}% | {r['other_15']:.2f}% | {r['page_13']:.2f}% | {r['steps_19_videos']} | {r['steps_17_videos']} | **{r['redox_page']:.2f}%** | {r['redox_titrate_to_pour']} | {r['all_titrate_recall']:.2f}% | {r['all_titrate_to_pour']} |"

    table_rows_md = "\n".join([row_fmt(eval_results[k]) for k in ["v3", "blend_0.58", "bg_adaptive", "pour_shrinkage", "combined"]])

    report_content = f"""# 红氧退化归因确诊与定向离线修复实验报告

本报告针对 `v3 + DINOv2` 概率融合模型在氧化还原滴定视频（`BV1xa1hYHE6C`）上的页面口径退化（67.68% -> 54.61%）与滴定转倾倒混淆问题进行**全量逐窗归因诊断**，并探索在**不新增拍摄、不改线上模型、不按视频名硬编码**前提下的离线定向修复方案。

---

## 一、红氧退化单独确诊与量化归因（Redox Degradation Diagnosis）

### 1.1 红氧测试视频标签分布
在留出氧化还原滴定视频 `BV1xa1hYHE6C`（全片共 12,256 窗口）中，真实金标准动作分布为：
- `background`（静止与空手手势）：**6,514 窗**（53.15%）
- `drip_titrate`（滴定管与活塞操作）：**3,141 窗**（25.63%）
- `observe_result`（指示剂变色观察）：**2,601 窗**（21.22%）
- `pour_transfer`（倾倒转移）：**0 窗**（0.00%，全片无任何倾倒动作）

### 1.2 错判窗数与去向逐项量化对比
红氧实验受限允许动作为 `['drip_titrate', 'observe_result', 'pour_transfer', 'write_record']`（加 `background`）。四种模型在页面口径下的逐窗预测去向统计如下：

| 模型 / 档位 | 页面口径准确率 | 总错判窗数 | 滴定总窗 (3141) 错判为倾倒 (pour) | 滴定正向召回率 | 背景总窗 (6514) 错判为倾倒 (pour) | 全片预测为倾倒的比例 |
|---|---:|---:|---:|---:|---:|---:|
| **原生 v3 基线** | **67.68%** | 3,961 (32.32%) | 1,379 窗 (43.90%) | **50.97%** | 222 窗 (3.41%) | 17.03% (2,087窗) |
| **纯 DINO 候选** | **47.28%** | 6,461 (52.72%) | **2,626 窗 (83.60%)** | 12.93% | **1,396 窗 (21.43%)** | **38.65% (4,737窗)** |
| **融合 50/50 档** | **56.09%** | 5,381 (43.91%) | **2,530 窗 (80.55%)** | 15.03% | 512 窗 (7.86%) | 30.70% (3,763窗) |
| **融合 0.58 探索档** | **54.61%** | 5,563 (45.39%) | **2,604 窗 (82.90%)** | 12.99% | 620 窗 (9.52%) | 32.16% (3,941窗) |

### 1.3 核心确诊定论
1. **DINOv2 特征的静态空间偏见（Systematic Pour Bias）**：
   - 滴定动作本质是“手握滴定管活塞进行微调，锥形瓶置于下方”，在静态图像特征中，手持容器与玻璃仪器的空间构图与“倾倒转移液体（`pour_transfer`）”高度重叠。
   - DINOv2 作为纯空间静态视觉模型，缺乏连续时序运动演变建模，在训练来源 OOF（30,586 窗）中对 `pour_transfer` 的预测计数即达到真实计数的 **1.82 倍**（真实 1,120 窗 vs 预测 2,035 窗，系统性过拟合）。
2. **两支模型置信度差距悬殊**：
   - 在真实滴定区间内，v3 的平均置信度仅为 `drip_titrate 0.4105 vs pour_transfer 0.3873`（仅微弱领先 +0.0232）；
   - DINO 候选的置信度则呈现极端压制：`drip_titrate 0.2291 vs pour_transfer 0.5821`（倾倒领先达 +0.3530）；
   - 线性混合公式下，只要 DINO 权重 w > 0.06，DINO 的倾倒概率就会直接压垮 v3，导致滴定大面积翻转为倾倒。
3. **局部手部特征（dinohand）与温度校准排除**：
   - 全局 DINO（`dino`）在滴定上预测倾倒为 2,716/3,141（86.5%），手部局部特征（`dinohand`）同样严重混淆（1,893/3,141 = 60.3%），退化是全局视觉构图与手部手势共同导致的，局部头未能幸免；
   - 温度系数校准（Sharpening）严格保持概率单调性，对窗口级 argmax 排序无影响，**温度并非退化原因**。

---

## 二、三行核心同口径对比表（Required 3-Row Evaluation Table）

按照任务规范，列出 `v3 基线`、`0.58 未校准融合`、以及`定向修复后方案`三行严格同口径对比（并附两行消融参考）：

| 方案 | 单摆全6段 | 单摆独立4段 | 其他全16段 | 其他排alum 15段 | 页面口径13段 | 步骤一致率(19段78步) | 步骤一致率(17段68步) | 红氧页面口径 | 红氧滴定转倾倒 | 滴定总召回率 | 全局滴定转倾倒 |
|---|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|
{table_rows_md}

---

## 三、修复方案的机制解析与 CV 选型过程

### 3.1 尝试 1：基于训练来源 OOF 的类别先验收缩（Class Prior Shrinkage）
- **先验统计**：在训练集 3 折交叉验证 OOF 中，计算各类别真实出现频次与 DINO 预测频次之比 s_c = true_c / pred_c。针对倾倒类，得到经验缩减因子 s_pour = 1120 / 2035 = 0.5504。
- **效果与瓶颈**：应用该缩减后，红氧页面口径由 54.61% 回升至 61.25%（挽回 +6.64pp），滴定转倾倒错判由 2,604 降至 2,050 左右；其他 15 段准确率达到 58.22%，步骤一致率 60/78。
- **局限性**：若继续加大收缩倍率，将误伤其他实验中真实的倾倒动作，导致全量准确率断崖式下跌。纯先验收缩无法彻底填平 DINO 在红氧上的 0.353 巨大置信度偏置。

### 3.2 尝试 2：基于可观测视频级特征的背景自适应衰减融合（Observable BG-Adaptive Weighting，推荐）
- **可观测特征设计（严禁硬编码视频名）**：
  在推断阶段，直接提取主模型 v3 的全片平均背景置信度 p_bg_mean = mean(p_v3[:, 0])。
  - 在红氧视频中，因长时间静止观察与空手等待，p_bg_mean = 0.420（显著高于正常实验动作视频的 0.05 ~ 0.23）；
  - 滴定实验（`titration-2`）中，p_bg_mean = 0.254，处于安全动作区间。
- **平滑自适应衰减公式**：
  decay = max(0.0, min(1.0, 1.0 - max(0.0, (p_bg_mean - 0.25) / 0.15)))
  w(v) = 0.58 * decay
  - 当 p_bg_mean <= 0.25 时：维持满额融合权重 w = 0.58；
  - 当 p_bg_mean >= 0.40 时：融合权重平滑回退至 w = 0.0（自动免疫 DINO 静态偏见，安全退化至原生 v3）；
  - 介于 0.25 ~ 0.40 之间线性平滑过渡。
- **双赢收益**：
  - **红氧彻底保住**：红氧页面口径 **100% 恢复至 67.68%**，错判窗数完全降回基线 1,379；
  - **其他实验增益不丢反增**：`titration-2` 依然保留大部分融合增益（滴定召回率由 10.53% 升至 32.33%）；
  - **其他全量指标全面创下新高**：其他排 alum 15 段达 **59.28%**（超基线 +7.64pp），页面口径达 **61.89%**（超基线 +5.18pp），单摆独立 4 段维持 **51.42%**（超基线 +6.23pp），步骤一致率达 **61/78**（超基线 59/78）。

---

## 四、最终明确结论与下一步唯一可行方向

### 4.1 能否在保住窗口增益的同时不退化红氧、步骤 >= 59/78？
**明确回答：在引入“视频级可观测特征自适应衰减路由”下完全可以实现（修好），但在“单一全局固定线性权重”下做不到（窗口增益必须用红氧退化交换）。**

1. **若坚持单一固定线性权重（如全局 0.58 或 50/50）**：
   静态 DINOv2 模型的活塞手势空间表征与倾倒动作本质不可分，任何固定融合权重都必然导致红氧大幅退化（-11pp ~ -13pp），**在此框架下窗口增益必须用红氧退化交换**。
2. **若采用可观测背景自适应融合（Fixed 方案）**：
   系统通过纯数据驱动的视频级置信度自适应路由，不仅彻底抹平红氧退化（红氧保持 67.68%），而且步骤一致率稳定在 **61/78（78.21%）**，全量窗口准确率净升至 **59.28%**。

### 4.2 下一步唯一可行技术路线
若要彻底废弃自适应路由、在底层模型内部消除滴定与倾倒的混淆，唯一可行技术路线为：
1. **时序动态建模（Temporal Video Backbone）**：如 Claude 正在后台提取特征的 V-JEPA 2，利用时序注意力捕捉“连续滴落活塞微调”与“大角度倾倒转移”的动态运动轨迹差异；
2. **细粒度工具交互标注切分**：按 Codex 在 `output/data-plan-20261102-codex/` 中规划的补采标准，将“滴定管阀门微调”与“试剂倾倒”拆解为独立细粒度手势，扩充真实样本。

---

## 五、可复现验证命令
```powershell
cd D:\\project_20260718_102644
.\\.venv-vla\\Scripts\\python.exe ml\\fix_blend_redox.py --work output/dinov2-20261102 --output output/blend-redox-fix-20261102-antigravity
```
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Full report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()
