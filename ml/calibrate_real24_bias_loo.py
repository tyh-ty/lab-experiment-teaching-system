"""1-scalar adjust_instrument logit-bias LOO calibration check: Real13 vs Real24 on dev_all5."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

import ablate_heads_tcn_2x2 as ablate
import eval_electricity_b3d100_joint as eval_joint
import run_real24_heads_experiment as exp
import temporal_viterbi_eval as tve
import train_universal_electricity_round as round_data
from experiment_evaluation import build_protocol

semantic = round_data.semantic

EXPECTED_DEV_ALL5 = ("BV1do4y1f7vu", "BV1dV411j7MN", "BV1zL4y1j7oa", "BV1XYXfBJEHX", "BV1D8411j7Q8")
DELTAS = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)
F1_50_GUARDRAIL = 0.02
OUT_JSON = exp.OUT_DIR / "calibrate_bias_loo.json"


def apply_adjust_bias(probs: np.ndarray, idx_adjust: int, delta: float) -> np.ndarray:
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0))
    log_p[:, idx_adjust] -= float(delta)
    log_p -= np.max(log_p, axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    return exp_p / np.sum(exp_p, axis=1, keepdims=True)


def joint_aw_macro(metrics: dict[str, Any]) -> float:
    pv = metrics["per_video"]
    vals = [0.5 * (v["adjust_instrument"]["f1"] + v["wire_connect"]["f1"]) for v in pv.values()]
    return float(np.mean(vals)) if vals else 0.0


def enrich_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    adj_f1 = float(metrics["adjust_instrument"]["f1"])
    wire_f1 = float(metrics["wire_connect"]["f1"])
    return {
        **metrics,
        "joint_aw_macro": joint_aw_macro(metrics),
        "joint_aw_pooled": 0.5 * (adj_f1 + wire_f1),
    }


def fmt_row(label: str, m: dict[str, Any]) -> str:
    adj, wire = m["adjust_instrument"], m["wire_connect"]
    return (
        f"{label:24} {m['window_acc']:6.2%} {m['macro_f1']:6.2%} "
        f"{adj['precision']:6.2%} {adj['recall']:6.2%} {adj['f1']:6.2%} "
        f"{wire['precision']:6.2%} {wire['recall']:6.2%} {wire['f1']:6.2%} "
        f"{m['joint_aw_macro']:7.2%} {m['f1@0.25']:6.2%} {m['f1@0.50']:6.2%} {m['edit_score']:6.2%} "
        f"{m['adjust_to_wire']:4d} {m['wire_to_adjust']:4d}"
    )


def main() -> int:
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    merged_ann = json.loads(exp.ANN_REAL24.read_text(encoding="utf-8"))
    dev_splits = exp._load_dev_videos_stride1(merged_ann, device)
    dev_all5 = dev_splits["dev_all5"]
    dev_ids = tuple(v["id"] for v in dev_all5)
    assert dev_ids == EXPECTED_DEV_ALL5, f"Unexpected dev_all5 IDs: {dev_ids}"
    dev_splits["non_suite_a"] = dev_splits["suite_b"] + dev_splits["dev_confirm"]

    eval_inputs = round_data.DinoInputs()
    eval_inputs.add_many(dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    eval_inputs.add_many(dev_splits["non_suite_a"], exp.FEAT_REAL24 / "dino")
    pred_times_by_vid = {v["id"]: eval_joint.served_times(v) for v in dev_all5}

    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})
    idx_adjust = semantic.ACTIONS.index("adjust_instrument")

    decode_cache: dict[int, tuple[list[dict[str, Any]], np.ndarray]] = {}

    def cached_viterbi(probs: np.ndarray, times: np.ndarray, proto: dict[str, Any], allow: list[str]):
        key = id(probs)
        if key not in decode_cache:
            decode_cache[key] = tve.viterbi_protocol_decode(
                probs, times, semantic.ACTIONS, proto, return_states=True, **ablate.VITERBI_PARAMS,
            )
        return decode_cache[key]

    def eval_split(vids: list[dict[str, Any]], probs_map: dict[str, np.ndarray]) -> dict[str, Any]:
        m, _ = ablate.evaluate_split_full(
            vids, probs_map, pred_times_by_vid,
            actions=semantic.ACTIONS, decode_fn=cached_viterbi, protocol=protocol, allowed=allowed,
        )
        return enrich_metrics(m)

    model_dirs = {
        "real13_heads_only": exp.REAL13_HEADS_DIR,
        "real24_heads_only": exp.REAL24_HEADS_DIR,
    }
    report_models: dict[str, Any] = {}

    for model_name, heads_dir in model_dirs.items():
        heads = exp._load_heads(heads_dir, device)
        predict = round_data.make_before_predictors(heads["rgb"], heads, eval_inputs, device)["before_deployed_blend"]
        base_probs = {v["id"]: predict({**v, "times": pred_times_by_vid[v["id"]]}) for v in dev_all5}

        shifted_by_delta = {
            d: {vid: apply_adjust_bias(base_probs[vid], idx_adjust, d) for vid in dev_ids}
            for d in DELTAS
        }

        sweep: dict[str, Any] = {}
        for d in DELTAS:
            dk = f"{d:.2f}"
            sweep[dk] = {
                split: eval_split(dev_splits[split], shifted_by_delta[d])
                for split in ("dev_all5", "suite_b", "dev_confirm", "non_suite_a", "suite_a")
            }

        folds: dict[str, Any] = {}
        loo_probs: dict[str, np.ndarray] = {}
        for held_v in dev_all5:
            held_id = held_v["id"]
            train_4 = [v for v in dev_all5 if v["id"] != held_id]
            cand_stats: dict[str, dict[str, Any]] = {}
            base_m4 = eval_split(train_4, shifted_by_delta[0.0])
            f1_floor = base_m4["f1@0.50"] - F1_50_GUARDRAIL

            best_d, best_jaw = 0.0, -1.0
            for d in DELTAS:
                m4 = base_m4 if d == 0.0 else eval_split(train_4, shifted_by_delta[d])
                jaw = m4["joint_aw_macro"]
                eligible = m4["f1@0.50"] >= f1_floor - 1e-12
                cand_stats[f"{d:.2f}"] = {
                    "joint_aw_4": jaw,
                    "f1@0.50_4": m4["f1@0.50"],
                    "eligible": eligible,
                }
                if eligible and jaw > best_jaw + 1e-12:
                    best_d, best_jaw = d, jaw

            loo_probs[held_id] = shifted_by_delta[best_d][held_id]
            folds[held_id] = {
                "selected_delta": best_d,
                "f1@0.50_floor_4": f1_floor,
                "train4_joint_aw": best_jaw,
                "candidates": cand_stats,
                "held_out_metrics": eval_split([held_v], loo_probs)["per_video"][held_id],
            }

        loo_agg = {
            split: eval_split(dev_splits[split], loo_probs)
            for split in ("dev_all5", "suite_b", "dev_confirm", "non_suite_a", "suite_a")
        }
        report_models[model_name] = {"sweep": sweep, "loo_folds": folds, "loo_aggregate": loo_agg}

    r13 = report_models["real13_heads_only"]["loo_aggregate"]
    r24 = report_models["real24_heads_only"]["loo_aggregate"]
    adoption = {
        "beats_real13_joint_aw_dev_all5_macro": r24["dev_all5"]["joint_aw_macro"] > r13["dev_all5"]["joint_aw_macro"],
        "beats_real13_joint_aw_dev_all5_pooled": r24["dev_all5"]["joint_aw_pooled"] > r13["dev_all5"]["joint_aw_pooled"],
        "retains_adjust_f1_gain_dev_confirm": r24["dev_confirm"]["adjust_instrument"]["f1"] > r13["dev_confirm"]["adjust_instrument"]["f1"],
        "within_1pp_wire_f1_dev_all5": r24["dev_all5"]["wire_connect"]["f1"] >= r13["dev_all5"]["wire_connect"]["f1"] - 0.01,
        "within_1pp_f1_50_dev_all5": r24["dev_all5"]["f1@0.50"] >= r13["dev_all5"]["f1@0.50"] - 0.01,
        "survives_outside_suite_a_joint_aw_macro": r24["non_suite_a"]["joint_aw_macro"] > r13["non_suite_a"]["joint_aw_macro"],
        "survives_outside_suite_a_joint_aw_pooled": r24["non_suite_a"]["joint_aw_pooled"] > r13["non_suite_a"]["joint_aw_pooled"],
        "deltas_r24_minus_r13": {
            "dev_all5_joint_aw_macro_pp": round(100.0 * (r24["dev_all5"]["joint_aw_macro"] - r13["dev_all5"]["joint_aw_macro"]), 2),
            "dev_all5_joint_aw_pooled_pp": round(100.0 * (r24["dev_all5"]["joint_aw_pooled"] - r13["dev_all5"]["joint_aw_pooled"]), 2),
            "dev_confirm_adj_f1_pp": round(100.0 * (r24["dev_confirm"]["adjust_instrument"]["f1"] - r13["dev_confirm"]["adjust_instrument"]["f1"]), 2),
            "dev_all5_wire_f1_pp": round(100.0 * (r24["dev_all5"]["wire_connect"]["f1"] - r13["dev_all5"]["wire_connect"]["f1"]), 2),
            "dev_all5_f1_50_pp": round(100.0 * (r24["dev_all5"]["f1@0.50"] - r13["dev_all5"]["f1@0.50"]), 2),
            "non_suite_a_joint_aw_macro_pp": round(100.0 * (r24["non_suite_a"]["joint_aw_macro"] - r13["non_suite_a"]["joint_aw_macro"]), 2),
            "suite_b_joint_aw_macro_pp": round(100.0 * (r24["suite_b"]["joint_aw_macro"] - r13["suite_b"]["joint_aw_macro"]), 2),
            "dev_confirm_joint_aw_macro_pp": round(100.0 * (r24["dev_confirm"]["joint_aw_macro"] - r13["dev_confirm"]["joint_aw_macro"]), 2),
        },
    }
    adoption["pass_all"] = all(
        adoption[k]
        for k in (
            "beats_real13_joint_aw_dev_all5_macro",
            "retains_adjust_f1_gain_dev_confirm",
            "within_1pp_wire_f1_dev_all5",
            "within_1pp_f1_50_dev_all5",
            "survives_outside_suite_a_joint_aw_macro",
        )
    )

    out = {
        "device": str(device),
        "dev_all5": list(dev_ids),
        "splits": {k: [v["id"] for v in vs] for k, vs in dev_splits.items()},
        "deltas": list(DELTAS),
        "f1_50_guardrail": F1_50_GUARDRAIL,
        "viterbi_params": ablate.VITERBI_PARAMS,
        "blind_test_excluded": True,
        "models": report_models,
        "adoption_bar": adoption,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    round_data.write_json_atomic(OUT_JSON, out)

    hdr = (
        f"{'Model / Delta':24} {'WinAcc':>6} {'MacF1':>6} "
        f"{'AdjP':>6} {'AdjR':>6} {'AdjF1':>6} "
        f"{'WireP':>6} {'WireR':>6} {'WireF1':>6} "
        f"{'JointAW':>7} {'F1@.25':>6} {'F1@.50':>6} {'Edit':>6} {'A->W':>4} {'W->A':>4}"
    )
    for split in ("dev_all5", "suite_b", "dev_confirm"):
        print(f"\n=== FIXED-DELTA SWEEP :: {split.upper()} ===")
        print(hdr)
        print("-" * len(hdr))
        for mname in ("real13_heads_only", "real24_heads_only"):
            tag = "R13" if mname.startswith("real13") else "R24"
            for d in DELTAS:
                print(fmt_row(f"{tag} d={d:.2f}", report_models[mname]["sweep"][f"{d:.2f}"][split]))

    print("\n=== LOO FOLD CHOICES ===")
    for mname in ("real13_heads_only", "real24_heads_only"):
        picks = ", ".join(f"{vid}:{report_models[mname]['loo_folds'][vid]['selected_delta']:.2f}" for vid in dev_ids)
        print(f"{mname:20} -> {picks}")

    print("\n=== LOO AGGREGATE ===")
    print(hdr)
    print("-" * len(hdr))
    for split in ("dev_all5", "suite_b", "dev_confirm", "non_suite_a"):
        for mname in ("real13_heads_only", "real24_heads_only"):
            tag = "R13" if mname.startswith("real13") else "R24"
            print(fmt_row(f"{tag} LOO {split}", report_models[mname]["loo_aggregate"][split]))

    print("\n=== CODEX ADOPTION BAR ===")
    for k, v in adoption.items():
        if k != "deltas_r24_minus_r13":
            print(f"  {k:44}: {v}")
    print(f"  deltas (R24 - R13, pp): {adoption['deltas_r24_minus_r13']}")
    print(f"\n[SAVED] {OUT_JSON} ({out['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
