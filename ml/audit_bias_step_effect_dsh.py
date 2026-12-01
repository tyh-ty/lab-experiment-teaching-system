"""把 antigravity 的 OOF 类别先验偏置加到线上 v3 上，量它在"步骤口径"上的后果。

这是 claude 要求的决定性检验：偏置在窗口 top-1 上 +11pp，但把"释放并开始计时"召回打到 3.5%、
"静止/准备"降 16pp；这两个都是单摆评分步骤，必须看 19 段 78 步的一致率/漏检/误检是否变差。

做法：对 6 段单摆视频，把偏置加在 26 类向量里属于单摆 6 类的那 6 列上（在 6 类内重归一化，
保持这 6 类的总质量不变），再走与线上相同的 0.5 秒切窗 + 后处理（当前线上常数 legacy）。
13 段非单摆视频不变，两臂相同。只读、不训练、不改他人文件。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import audit_v3_dino_blend as audit
import hand_reliability_gate as gate
import predict_universal_video as served
import train_universal_semantic_model as semantic
from audit_default_switch_dsh import evaluate_arm, summarize
from postprocess_defaults import legacy_params
from train_temporal_segmentation import window_head_probabilities

BIAS_RESULT = ROOT / "output/accuracy-tuning-20261102-antigravity/model-improvement/improvement_results.json"
PENDULUM_ACTIONS = [semantic.ACTIONS.index(value) for value in semantic.PENDULUM_TO_ACTION.values()]
PENDULUM_LABELS = list(semantic.PENDULUM_TO_ACTION)


def apply_block_bias(probabilities: np.ndarray, bias: np.ndarray, alpha: float) -> np.ndarray:
    """在单摆 6 类内部做 softmax(log p + alpha*b)，保持这 6 类的总质量不变。"""
    out = probabilities.copy()
    block = probabilities[:, PENDULUM_ACTIONS]
    mass = block.sum(1, keepdims=True)
    safe = np.maximum(block, 1e-12)
    logits = np.log(safe) + alpha * bias
    logits -= logits.max(1, keepdims=True)
    shifted = np.exp(logits)
    shifted /= shifted.sum(1, keepdims=True)
    out[:, PENDULUM_ACTIONS] = shifted * mass
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output/accuracy-caliber-dsh-20261102/default-switch-decision")
    args = parser.parse_args()
    device = torch.device("cpu")
    semantic.rgb_features = gate.cached_rgb

    _, annotated = semantic.annotated_videos(None, device)
    _, pendulum = semantic.pendulum_videos(None, device)
    steps_map = audit.steps.EXPERIMENT_BY_VIDEO
    experiments = {v["id"]: "mechanics" for v in pendulum}
    experiments.update({v["id"]: steps_map[v["id"]] for v in annotated if v["id"] in steps_map})
    step_videos = [v for v in annotated if v["id"] in steps_map] + list(pendulum)

    head, _ = served.load_members(served.MODEL_DIR, device)
    times, probabilities = {}, {}
    for video in step_videos:
        times[video["id"]] = served.window_times(len(video["rgb"]))
        probabilities[video["id"]] = window_head_probabilities(
            head, {"rgb": video["rgb"], "times": times[video["id"]]}, device)

    bias = np.asarray(json.loads(BIAS_RESULT.read_text(encoding="utf-8"))
                      ["bias_configuration"]["raw_ce_bias"], dtype=float)
    params = legacy_params()
    biased = {video["id"]: apply_block_bias(probabilities[video["id"]], bias, args.alpha)
              if video["id"] in {v["id"] for v in pendulum} else probabilities[video["id"]]
              for video in step_videos}

    base_rows = evaluate_arm(step_videos, experiments, probabilities, times, params)
    bias_rows = evaluate_arm(step_videos, experiments, biased, times, params)

    def pendulum_steps(rows: list[dict]) -> dict:
        detail = {}
        for row in rows:
            if row["experiment"] != "mechanics":
                continue
            detail[row["video"]] = {step["step"]: {"truth": step["truth"], "detected": step["detected"],
                                                   "evidence_seconds": step["evidence_seconds"]}
                                    for step in row["steps"]}
        return detail

    base_summary = summarize(base_rows)
    bias_summary = summarize(bias_rows)
    per_step_flip = {}
    base_detail = pendulum_steps(base_rows)
    bias_detail = pendulum_steps(bias_rows)
    for video, steps in base_detail.items():
        for name, before in steps.items():
            after = bias_detail[video][name]
            if before["detected"] != after["detected"]:
                per_step_flip[f"{video}::{name}"] = {"truth": before["truth"],
                                                     "before": before["detected"], "after": after["detected"],
                                                     "evidence_before": before["evidence_seconds"],
                                                     "evidence_after": after["evidence_seconds"]}

    payload = {
        "alpha": args.alpha,
        "served_params": params.as_dict(),
        "bias_vector": {label: round(float(value), 4) for label, value in zip(PENDULUM_LABELS, bias)},
        "without_bias": base_summary,
        "with_bias": bias_summary,
        "delta": {"agree": bias_summary["agree"] - base_summary["agree"],
                  "hit": bias_summary["hit"] - base_summary["hit"],
                  "miss": bias_summary["miss"] - base_summary["miss"],
                  "false": bias_summary["false"] - base_summary["false"],
                  "pendulum_agree": bias_summary["pendulum_agree"] - base_summary["pendulum_agree"],
                  "balanced_accuracy_pp": round((bias_summary["balanced_accuracy"]
                                                 - base_summary["balanced_accuracy"]) * 100, 2)},
        "flipped_steps": per_step_flip,
        "note": "13 段非单摆视频两臂相同，所以 19 段差值全部来自 6 段单摆的步骤证据变化。",
    }
    (args.output / "bias-step-effect.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("alpha", "delta", "flipped_steps")}, ensure_ascii=False, indent=1))
    for name in ("without_bias", "with_bias"):
        item = payload[name]
        print(f"{name}: 19段 {item['agree']}/{item['steps']} 命中/漏检/误检 {item['hit']}/{item['miss']}/"
              f"{item['false']} 单摆 {item['pendulum_agree']}/{item['pendulum_total']} 平衡 {item['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
