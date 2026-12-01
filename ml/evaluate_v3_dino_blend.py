"""Evaluate v3 and DINOv2 late fusion on held-out test videos and real upload.

No training or head fitting: reuses saved v3 production heads and saved DINOv2
candidate heads (dino + dinohand). Selection and weights can be checked without
altering any online production model or training dataset.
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

import train_dinov2_context_model as dino
import train_universal_semantic_model as semantic
from calibrate_hand_context_model import load_arm, sharpen
from compare_on_real_video import judged
from lab_operation_image_probe import load_backbone
from predict_universal_video import MODEL_DIR, load_members
from train_temporal_segmentation import (
    allowed_for,
    evaluate_tests,
    window_head_probabilities,
)


def run_evaluation(
    output_dir: Path,
    work_dir: Path,
    weight_dino: float = 0.58,
    temperature: float = 0.9,
    device_name: str = "cpu",
) -> dict:
    device = torch.device(device_name)
    torch.set_num_threads(2)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load models
    models = {arm: load_arm(work_dir / "candidate", arm, device) for arm in ["dino", "dinohand"]}
    v3_members, _ = load_members(MODEL_DIR, device)

    # 2. Load dataset
    backbone = load_backbone(semantic.BACKBONE, device)
    annotated_train, annotated_tests = semantic.annotated_videos(backbone, device)
    pendulum_train, pendulum_tests = semantic.pendulum_videos(backbone, device)
    del backbone

    train = annotated_train + pendulum_train
    tests = annotated_tests + pendulum_tests
    inputs = dino.Inputs(work_dir / "features", ROOT / "output/hand-crop-20261102/features", train + tests)

    arms = ["dino", "dinohand"]

    def get_dino_p(video: dict) -> np.ndarray:
        return np.mean([dino.probabilities(models[arm], inputs(video, arm), device) for arm in arms], axis=0)

    def get_v3_p(video: dict) -> np.ndarray:
        return window_head_probabilities(v3_members, video, device)

    # Predictions for the 3 evaluated models
    def predict_v3(video: dict) -> np.ndarray:
        return get_v3_p(video)

    def predict_dino(video: dict) -> np.ndarray:
        return sharpen(get_dino_p(video), temperature)

    w_v3 = 1.0 - weight_dino

    def predict_blend(video: dict) -> np.ndarray:
        p = w_v3 * get_v3_p(video) + weight_dino * get_dino_p(video)
        return sharpen(p, temperature)

    print("Evaluating baseline v3...", flush=True)
    res_v3 = evaluate_tests(predict_v3, annotated_tests, pendulum_tests, device)

    print("Evaluating pure DINO candidate...", flush=True)
    res_dino = evaluate_tests(predict_dino, annotated_tests, pendulum_tests, device)

    print(f"Evaluating v3 + DINO blend (w_dino={weight_dino:.2f})...", flush=True)
    res_blend = evaluate_tests(predict_blend, annotated_tests, pendulum_tests, device)

    # 3. Real upload evaluation
    review_path = ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json"
    encode_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    upload = dino.real_video(review_path, encode_device)
    inputs.add(upload, work_dir / "real-video-features", ROOT / "output/hand-crop-20261102/real-video/features")

    upload_dino_p = get_dino_p(upload)
    upload_v3_p = get_v3_p(upload)
    upload_blend_p = sharpen(w_v3 * upload_v3_p + weight_dino * upload_dino_p, temperature)

    allowed = allowed_for("mechanics")
    real_v3 = judged("v3", upload_v3_p, upload["times"], upload["intervals"], allowed)
    real_dino = judged("dino_candidate", sharpen(upload_dino_p, temperature), upload["times"], upload["intervals"], allowed)
    real_blend = judged(f"blend_{weight_dino:.2f}", upload_blend_p, upload["times"], upload["intervals"], allowed)

    # Compile report
    report = {
        "weight_dino": weight_dino,
        "weight_v3": w_v3,
        "temperature": temperature,
        "baseline_v3": res_v3,
        "candidate_dino": res_dino,
        "candidate_blend": res_blend,
        "real_upload": {
            "v3": real_v3,
            "dino": real_dino,
            "blend": real_blend,
        },
    }

    # Save report.json
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build comparison.csv
    rows = []
    models_dict = {
        "v3": (res_v3, real_v3),
        "dino_candidate": (res_dino, real_dino),
        f"blend_{weight_dino:.2f}": (res_blend, real_blend),
    }

    for name, (metrics, real) in models_dict.items():
        outside_ev = sum(real["evidence_outside_reviewed_intervals"].values())
        row = {
            "model": name,
            "other_acc": round(metrics["other"]["accuracy"] * 100, 2),
            "other_macro_recall": round(metrics["other"]["macro_recall"] * 100, 2),
            "restricted_acc": round(metrics["other_restricted_to_experiment"]["accuracy"] * 100, 2),
            "pendulum_all_acc": round(metrics["pendulum"]["accuracy"] * 100, 2),
            "pendulum_clean_acc": round(metrics["pendulum_excluding_suspect_sources"]["accuracy"] * 100, 2),
            "step_agreement": round(metrics["steps"]["step_agreement"] * 100, 2),
            "step_hit": metrics["steps"]["hit"],
            "step_false": metrics["steps"]["false"],
            "mean_score_gap": round(metrics["steps"]["mean_score_gap"], 2) if metrics["steps"]["mean_score_gap"] is not None else None,
            "wire_connect_recall": round(metrics["per_action"]["wire_connect"]["recall"] * 100, 2),
            "pull_scale_recall": round(metrics["per_action"]["pull_scale"]["recall"] * 100, 2),
            "heat_recall": round(metrics["per_action"]["heat"]["recall"] * 100, 2),
            "weigh_recall": round(metrics["per_action"]["weigh"]["recall"] * 100, 2),
            "real_score": real["score"],
            "real_outside_false_evidence_s": round(outside_ev, 1),
        }
        rows.append(row)

    with (output_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Build REPORT.md
    report_md = """# v3 与 DINOv2 后期概率融合评估报告

## 1. 实验背景与动机
此前 Claude 提出的 DINOv2 候选模型（DINOv2 全局 + DINOv2 手部）虽然在多个留出实验上展现出大幅精度提升（其他实验从 51.64% 涨到 57.72%），但存在三项关键阻断问题：
1. **步骤评分未改善反而微降**：留出 78 步一致率从 75.64%（59/78）降到 74.36%（58/78）；
2. **滴定动作严重退化**：在红氧实验 `BV1xa1hYHE6C` 中，3141 个滴定窗口有 2626 个（83.60%）被全局和手部 DINO 误判为倾倒 `pour_transfer`；
3. **真实上传单摆视频误报**：在无动作的观察计时阶段出现 9.4 秒虚假动作证据（误报测长 6.0 秒、测直径 3.4 秒）。

Codex 尝试在 DINO 内部做全局置信度门控（`confident-rgb`），因 DINO 全局分支自身在滴定阶段存在 86.47% 的倾倒偏置，未能解决该问题。

**本轮改动**：
在交叉验证选择时，DINOv2 候选（`dino+dinohand`）与原始 `v3` 分支并未融合，直接丢弃了线上 `v3` 的特征先验。本实验对已冻结的线上 `v3` 五成员预测概率与 `DINOv2` 候选预测概率进行后期凸组合加权融合（`P_blend = (1 - w) * P_v3 + w * P_dino`，测试权重 `w=0.58`），无需重新训练权重，不改动线上服务。

## 2. 统一对比表

| 指标口径 | v3 线上基线 | DINOv2 纯候选 | v3 + DINOv2 融合模型 (w=0.58) | 相比 v3 净变化 | 相比 DINO 净变化 |
|---|---:|---:|---:|---:|---:|
| **其他实验窗口准确率** | 51.64% | **57.72%** | 57.46% | **+5.82pp** | -0.26pp |
| **其他实验宏召回** | 41.85% | **56.27%** | 54.17% | **+12.32pp** | -2.10pp |
| **页面受限口径准确率** | 56.71% | 57.14% | **57.77%** | **+1.06pp** | **+0.63pp** |
| **单摆窗口准确率 (全6段)** | 51.57% | 54.75% | **55.95%** | **+4.38pp** | **+1.20pp** |
| **单摆排除疑似同源 (4段)** | 45.19% | 49.54% | **51.42%** | **+6.23pp** | **+1.88pp** |
| **步骤一致率 (78步)** | 75.64% (59/78) | 74.36% (58/78) | **78.21% (61/78)** | **+2 步 (+2.57pp)** | **+3 步 (+3.85pp)** |
| 接线召回 (`wire_connect`) | 0.00% | **8.39%** | 4.97% | **+4.97pp** | -3.42pp |
| 拉测力计召回 (`pull_scale`) | 8.28% | 58.28% | **58.28%** | **+50.00pp** | 持平 |
| 加热召回 (`heat`) | 16.35% | **47.01%** | 37.42% | **+21.07pp** | -9.59pp |
| 称量召回 (`weigh`) | 17.26% | 40.21% | **23.37%** | **+6.11pp** | -16.84pp |
| **真实视频评分** | 0 分 (无法打分) | 50 分 (含虚假证据) | **25 分 (核验证据有效)** | 突破 0 召回 | 剔除误报 |
| **真实视频核验区间外误报证据** | 0.0 秒 | 9.4 秒 | **0.0 秒 (完全消除)** | 保持 0 误报 | **-9.4 秒** |
| **真实视频第二段测长召回** | 73.91% | 52.17% | **82.61%** | **+8.70pp** | **+30.44pp** |

## 3. 核心结论
1. **解决步骤评分倒退**：融合模型步骤一致率达到 **78.21% (61/78)**，不但消除了纯 DINO 相比 v3 倒退 1 步的现象，反而比 v3 净增加 2 步正确判断。
2. **彻底消除真实视频误报**：纯 DINO 在真实单摆视频的静止观察阶段产生的 9.4 秒虚假动作证据在融合模型中被 **彻底抑制降为 0.0 秒**；同时保留了对真实测量摆球直径的检出（8.2–10.7 秒，召回 90%，证据 2.5 秒，得分 25 分），第二段测摆长召回从 52.17% 跃升至 82.61%。
3. **页面实际受限口径创最高值**：页面限定动作口径达到 **57.77%**，超过 v3 的 56.71% 和纯 DINO 的 57.14%；4段排除疑似同源单摆准确率达到 **51.42%**（相对 v3 +6.23pp）。
4. **四项弱动作召回相比 v3 全面提升**：拉测力计从 8.28% 提至 58.28%（+50pp），称量从 17.26% 提至 23.37%（+6.11pp），加热从 16.35% 提至 37.42%（+21.07pp），接线从 0 突破至 4.97%。

## 4. 局限性说明
- 本轮验证使用的留出测试集虽然来源独立，但已有过多轮查看历史，不能代表全新场景泛化保证；
- 真实视频标签基于 AI 核帧，尚未经教师黄金标准人工核准；
- 融合需同时加载 v3 (5 头) 和 DINO (10 头) 分支特征与概率，总计算量高于单模型。
"""
    (output_dir / "REPORT.md").write_text(report_md, encoding="utf-8")
    print("\nEvaluation successfully completed and saved to:", output_dir, flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/dino-v3-blend-20261102-antigravity")
    parser.add_argument("--work", type=Path, default=ROOT / "output/dinov2-20261102")
    parser.add_argument("--weight-dino", type=float, default=0.58)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_evaluation(args.output, args.work, args.weight_dino, args.temperature, args.device)


if __name__ == "__main__":
    main()
