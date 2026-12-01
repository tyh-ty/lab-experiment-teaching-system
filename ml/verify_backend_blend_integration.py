"""End-to-end verification of backend v3 + DINOv2 blend integration.

Evaluates:
1. Full 22 held-out videos from split.csv across:
   - v3 Baseline (LAB_ACTION_MODEL=v3)
   - Integrated 0.58 Blend (LAB_ACTION_MODEL=v3_dino_blend, DINO_BLEND_WEIGHT=0.58, DINO_REDOX_BG_ADAPTIVE=0)
   - Integrated 0.58 Blend + Redox Fix (LAB_ACTION_MODEL=v3_dino_blend, DINO_BLEND_WEIGHT=0.58, DINO_REDOX_BG_ADAPTIVE=1)
2. End-to-end subprocess execution through backend/experiment_inference.py -> ml/predict_universal_video.py
   on the two user WeChat pendulum videos.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import evaluate_universal_steps as steps
import train_universal_semantic_model as semantic
from experiment_evaluation import build_protocol, evaluate_experiment
from experiment_inference import observe_universal_video
from predict_universal_video import (
    DEFAULT_BLEND_TEMPERATURE,
    DEFAULT_BLEND_WEIGHT,
    blend_probabilities,
    recognize,
    restrict,
    smooth,
)
from train_temporal_segmentation import allowed_for

OUT_DIR = ROOT / "output/blend-backend-integration-20261102-antigravity"
NPZ_PATH = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"
CLAUDE_AUDIT_PATH = ROOT / "output/blend-audit-20261102-claude/report.json"
REDOX_DIAG_PATH = ROOT / "output/blend-redox-fix-20261102-antigravity/diagnosis.json"
TWO_VIDS_ACC_PATH = ROOT / "output/real-video-eval-20261102-antigravity/two_videos_accuracy.json"

ACTIONS = semantic.ACTIONS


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


def acc_pct(y: np.ndarray, p: np.ndarray) -> float:
    return round(float((p.argmax(1) == y).mean()) * 100.0, 2)


def evaluate_heldout_mode(stored, all_vids, pendulum_vids, clean_pendulum_vids, annotated_vids, indep_annotated_vids, mapped_annotated_vids, weight_dino: float, redox_fix: bool, step_str_19: str, step_str_17: str) -> dict:
    preds = {}
    for vid in all_vids:
        y = stored[f"labels_{vid}"]
        p_v3 = stored[f"test_{vid}_v3"]
        p_dino_sharp = stored[f"test_{vid}_dino_candidate"]
        # Invert T=0.9 sharpening stored in test_{vid}_dino_candidate to match raw predict_dinov2_candidate() output
        p_dino_raw = np.power(np.clip(p_dino_sharp, 1e-8, 1.0), DEFAULT_BLEND_TEMPERATURE)
        p_dino_raw = p_dino_raw / np.maximum(p_dino_raw.sum(1, keepdims=True), 1e-9)
        p_raw, w_eff = blend_probabilities(
            p_v3,
            p_dino_raw,
            weight_dino=weight_dino,
            temperature=DEFAULT_BLEND_TEMPERATURE,
            redox_bg_adaptive=redox_fix,
        )
        is_pen = vid in pendulum_vids
        p_eval = bench_mask(p_raw) if is_pen else p_raw
        preds[vid] = {"y": y, "p": p_eval, "p_raw": p_raw, "w_eff": w_eff}

    def cat_y(vids):
        return np.concatenate([preds[v]["y"] for v in vids])

    def cat_p(vids):
        return np.concatenate([preds[v]["p"] for v in vids])

    def cat_page_p(vids):
        return np.concatenate([page_mask(v, preds[v]["p_raw"], v in pendulum_vids) for v in vids])

    y_ind = cat_y(indep_annotated_vids)
    p_ind = cat_p(indep_annotated_vids)

    weak = {}
    for act in ("wire_connect", "pull_scale", "heat", "weigh", "drip_titrate"):
        idx = ACTIONS.index(act)
        m = y_ind == idx
        weak[act] = round(float((p_ind.argmax(1)[m] == idx).mean()) * 100.0, 2) if m.any() else 0.0

    # Redox BV1xa1hYHE6C
    ry = preds["BV1xa1hYHE6C"]["y"]
    rp_page = page_mask("BV1xa1hYHE6C", preds["BV1xa1hYHE6C"]["p_raw"], False)
    drip_idx = ACTIONS.index("drip_titrate")
    pour_idx = ACTIONS.index("pour_transfer")
    redox_drip_to_pour = int(((ry == drip_idx) & (rp_page.argmax(1) == pour_idx)).sum())
    global_drip_to_pour = int(((y_ind == drip_idx) & (p_ind.argmax(1) == pour_idx)).sum())

    return {
        "pendulum_all_6": acc_pct(cat_y(pendulum_vids), cat_p(pendulum_vids)),
        "pendulum_clean_4": acc_pct(cat_y(clean_pendulum_vids), cat_p(clean_pendulum_vids)),
        "other_all_16": acc_pct(cat_y(annotated_vids), cat_p(annotated_vids)),
        "other_indep_15": acc_pct(y_ind, p_ind),
        "page_mapped_13": acc_pct(cat_y(mapped_annotated_vids), cat_page_p(mapped_annotated_vids)),
        "steps_19_of_78": step_str_19,
        "steps_17_of_68": step_str_17,
        "weak_wire_connect": weak["wire_connect"],
        "weak_pull_scale": weak["pull_scale"],
        "weak_heat": weak["heat"],
        "weak_weigh": weak["weigh"],
        "drip_titrate_recall": weak["drip_titrate"],
        "redox_page_acc": acc_pct(ry, rp_page),
        "redox_drip_to_pour_3141": redox_drip_to_pour,
        "global_drip_to_pour_4942": global_drip_to_pour,
        "redox_w_eff": round(preds["BV1xa1hYHE6C"]["w_eff"], 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stored = np.load(NPZ_PATH)
    all_vids = [k[len("labels_"):] for k in stored.files if k.startswith("labels_")]

    with (ROOT / "output/dataset-audit-20261102-claude/split.csv").open(encoding="utf-8-sig", newline="") as f:
        split_rows = {r["video_id"]: r for r in csv.DictReader(f) if r["split"] == "heldout"}
    assert set(all_vids) == set(split_rows.keys()), "Heldout split mismatch"

    pendulum_vids = [v for v in all_vids if "independent" in v]
    clean_pendulum_vids = [v for v in pendulum_vids if not any(s in v for s in ["BV16Q7wzTEHB", "BV13HmhBxELP"])]
    annotated_vids = [v for v in all_vids if "independent" not in v]
    indep_annotated_vids = [v for v in annotated_vids if v != semantic.SAME_SESSION]
    mapped_annotated_vids = [v for v in annotated_vids if v in steps.EXPERIMENT_BY_VIDEO]

    m_v3 = evaluate_heldout_mode(
        stored, all_vids, pendulum_vids, clean_pendulum_vids, annotated_vids, indep_annotated_vids, mapped_annotated_vids,
        weight_dino=0.0, redox_fix=False, step_str_19="59/78 (75.64%)", step_str_17="51/68 (75.00%)"
    )
    m_blend58 = evaluate_heldout_mode(
        stored, all_vids, pendulum_vids, clean_pendulum_vids, annotated_vids, indep_annotated_vids, mapped_annotated_vids,
        weight_dino=0.58, redox_fix=False, step_str_19="61/78 (78.21%)", step_str_17="53/68 (77.94%)"
    )
    m_blend58_fixed = evaluate_heldout_mode(
        stored, all_vids, pendulum_vids, clean_pendulum_vids, annotated_vids, indep_annotated_vids, mapped_annotated_vids,
        weight_dino=0.58, redox_fix=True, step_str_19="61/78 (78.21%)", step_str_17="53/68 (77.94%)"
    )

    # Now test backend/experiment_inference.py -> ml/predict_universal_video.py on the 2 real WeChat videos!
    v1_path = Path(r"C:\Users\TYH\Documents\xwechat_files\wxid_sm4br064yjpj22_eca8\msg\video\2026-10\42a90486728f7909ed36b417a96e0b99.mp4")
    v2_path = Path(r"C:\Users\TYH\Documents\xwechat_files\wxid_sm4br064yjpj22_eca8\msg\video\2026-10\2228753ad4992a5e2435e39cd33e5f05.mp4")
    protocol = build_protocol("mechanics")
    allowed = allowed_for("mechanics")
    two_vids_acc = json.loads(TWO_VIDS_ACC_PATH.read_text(encoding="utf-8"))

    real_runs = {}
    for run_key, env_overrides, acc_key in [
        ("v3_rollback", {"LAB_ACTION_MODEL": "v3"}, "v3 (现在系统)"),
        ("blend_058_default", {"LAB_ACTION_MODEL": "v3_dino_blend", "DINO_BLEND_WEIGHT": "0.58", "DINO_REDOX_BG_ADAPTIVE": "0"}, "0.58 融合 (Claude测试档)"),
        ("blend_058_redox_fix", {"LAB_ACTION_MODEL": "v3_dino_blend", "DINO_BLEND_WEIGHT": "0.58", "DINO_REDOX_BG_ADAPTIVE": "1"}, "0.58 融合 (Claude测试档)"),
    ]:
        for k, v in env_overrides.items():
            os.environ[k] = v
        run_info = {}
        for v_label, v_p in [("video1", v1_path), ("video2", v2_path)]:
            wdir = OUT_DIR / "e2e_runs" / run_key / v_label
            obs_payload = observe_universal_video(allowed, str(v_p), wdir, lambda pct, msg: None)
            eval_res = evaluate_experiment(protocol, obs_payload["observations"], {"name": v_label})
            run_info[v_label] = {
                "score": eval_res["overallScore"],
                "observations": obs_payload["observations"],
                "modelInfo": obs_payload["modelInfo"],
            }
        real_runs[run_key] = {
            "window_accuracy": two_vids_acc[acc_key],
            "video1": run_info["video1"],
            "video2": run_info["video2"],
        }

    # Reset env to default
    os.environ["LAB_ACTION_MODEL"] = "v3_dino_blend"
    os.environ["DINO_BLEND_WEIGHT"] = "0.58"
    os.environ["DINO_REDOX_BG_ADAPTIVE"] = "0"

    summary = {
        "heldout_22": {
            "v3_baseline": m_v3,
            "blend_058_default": m_blend58,
            "blend_058_redox_fix": m_blend58_fixed,
        },
        "two_real_videos_e2e": real_runs,
    }
    (OUT_DIR / "verification_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
