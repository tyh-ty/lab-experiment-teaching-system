"""Check DINO-heavy and hand-present-gated head fusion on dev_all (strictly excluding blind test).

Evaluates 3 head mixtures (with T=0.9 sharpening) across:
  - w_mstcn2=0.35, T_tcn=1.0 (primary)
  - w_mstcn2=0.35, T_tcn=1.5 (extra reference)
  - w_mstcn2=0.0 (heads-only reference)
using Viterbi (stay_bonus=2.0, order_penalty=1.0, background_bias=0.5,
minimum_confidence=0.35, min_segment_seconds=1.0).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for rel in ("ml", "backend"):
    if str(ROOT / rel) not in sys.path:
        sys.path.insert(0, str(ROOT / rel))

import ablate_heads_tcn_2x2 as ablate
from diagnose_adjust_vs_wire import (
    assert_not_blind_test,
    load_merged_electricity_videos,
    load_suite_a_video,
    write_json_atomic,
)

DEFAULT_OUTPUT = ROOT / "output/electricity-real13-b3d400-joint-strat65/check_dino_heavy_fusion.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--heads-dir", type=Path, default=ablate.DEFAULT_HEADS_DIR)
    p.add_argument("--mstcn2-dir", type=Path, default=ablate.DEFAULT_MSTCN2_DIR)
    p.add_argument("--merged-annotations", type=Path, default=ablate.DEFAULT_MERGED_ANNOTATIONS)
    p.add_argument("--merged-features", type=Path, default=ablate.DEFAULT_MERGED_FEATURES)
    p.add_argument("--suite-a-annotations", type=Path, default=ablate.DEFAULT_SUITE_A_ANNOTATIONS)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return p


def print_summary(report: dict[str, Any]) -> None:
    hdr = (
        f"{'Variant':28} {'WinAcc':>6} {'MacF1':>6} "
        f"{'AdjP':>6} {'AdjR':>6} {'AdjF1':>6} "
        f"{'WireP':>6} {'WireR':>6} {'WireF1':>6} "
        f"{'F1@.25':>6} {'F1@.50':>6} {'Edit':>6} {'A->W':>5} {'W->A':>5}"
    )
    order = report["variant_order"]
    variants = report["variants"]

    print("\n=== HAND-PRESENT CONTEXT FRACTION (f_t) ===", flush=True)
    for vid, s in report["hand_present_stats"].items():
        print(
            f"  {vid:14} n={s['windows']:4d} mean={s['mean']:.3f} med={s['median']:.3f} "
            f"f==0:{s['frac_zero']:.1%} f==1:{s['frac_one']:.1%}",
            flush=True,
        )

    for split_key, title in (("dev_all", "DEV_ALL (3 videos)"), ("suite_b", "SUITE_B (2 videos)")):
        print(f"\n=== VITERBI :: {title} ===", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in order:
            print(ablate._fmt_metrics_row(name, variants[name]["metrics"][split_key]), flush=True)

    print("\n=== VITERBI :: PER-VIDEO ===", flush=True)
    for vid in report["datasets"]["dev_all"]:
        print(f"\n[{vid}]", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in order:
            print(ablate._fmt_metrics_row(name, variants[name]["metrics"]["dev_all"]["per_video"][vid]), flush=True)

    mhdr = f"{'Variant':28} {'adjust_interior':>20} {'adjust_boundary':>20} {'wire_interior':>20}"
    for split_key, title in (("dev_all", "DEV_ALL"), ("suite_b", "SUITE_B")):
        print(f"\n=== PRE-DECODE MARGINS (mean / med / frac>0) :: {title} ===", flush=True)
        print(mhdr, flush=True)
        print("-" * len(mhdr), flush=True)
        for name in order:
            m = variants[name]["margins"][split_key]["aggregate"]
            print(
                f"{name:28} {ablate._fmt_margin_cell(m['adjust_interior']):>20} "
                f"{ablate._fmt_margin_cell(m['adjust_boundary']):>20} "
                f"{ablate._fmt_margin_cell(m['wire_interior']):>20}",
                flush=True,
            )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    assert_not_blind_test(
        args.merged_annotations, args.merged_features, args.suite_a_annotations, args.output,
    )
    output_path = args.output.resolve()
    if any(output_path.is_relative_to(ROOT / p) for p in ("backend/models", "ml/config")):
        raise ValueError("--output must be outside backend/models and ml/config")

    import torch
    import eval_electricity_b3d100_joint as joint_eval
    import predict_universal_video as served
    import run_electricity_b3d100_mstcn2 as mstcn
    import temporal_viterbi_eval as tve
    import train_hand_context_model as hand
    import train_temporal_segmentation as seg
    import train_universal_electricity_round as round_data
    from calibrate_hand_context_model import sharpen
    from experiment_evaluation import build_protocol
    from mstcn2_model import FrameFeatureStore

    semantic = round_data.semantic
    started = time.monotonic()
    torch.set_num_threads(4)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    suite_a = [load_suite_a_video(args.suite_a_annotations, device)]
    _train13, suite_b = load_merged_electricity_videos(args.merged_annotations, args.merged_features, device)
    dev_all = suite_a + suite_b
    dev_ids = [v["id"] for v in dev_all]
    if set(dev_ids) != set(ablate.EXPECTED_DEV_IDS):
        raise ValueError(f"Expected dev_all IDs {ablate.EXPECTED_DEV_IDS}, got {dev_ids}")
    print(f"[DATA] device={device} dev_all={dev_ids}", flush=True)

    candidate_cfg = joint_eval.load_mstcn2_config(args.mstcn2_dir)
    joint_eval.check_head_files(args.heads_dir)

    inputs = round_data.DinoInputs()
    inputs.add_many(suite_a, round_data.FROZEN_DINO_FEATURES)
    inputs.add_many(suite_b, args.merged_features / "dino")

    store = FrameFeatureStore(candidate_cfg["feature_set"], round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_a, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_b, args.merged_features / "dino")

    new_rgb, new_actions = round_data.load_members(args.heads_dir / "universal-v3", device)
    if new_actions != semantic.ACTIONS:
        raise ValueError("Candidate window head action vocabulary mismatch")
    new_dino = {arm: round_data.load_arm(args.heads_dir / "dino-candidate", arm, device) for arm in ("dino", "dinohand")}
    predict_mstcn2 = joint_eval.make_tcn_predictor(args.mstcn2_dir, candidate_cfg, store, device)

    pred_times: dict[str, np.ndarray] = {}
    p_rgb: dict[str, np.ndarray] = {}
    p_dino: dict[str, np.ndarray] = {}
    p_hand: dict[str, np.ndarray] = {}
    p_tcn: dict[str, np.ndarray] = {}
    f_hand: dict[str, np.ndarray] = {}
    hand_stats: dict[str, dict[str, Any]] = {}

    for video in dev_all:
        vid = video["id"]
        pt = served.window_times(len(video["rgb"]))
        pred_times[vid] = pt
        v_grid = {**video, "times": pt}
        x_hand = inputs(v_grid, "dinohand")
        ft = np.clip(np.asarray(x_hand[:, -1], dtype=np.float64), 0.0, 1.0)
        f_hand[vid] = ft
        hand_stats[vid] = {
            "windows": int(len(ft)),
            "mean": float(ft.mean()),
            "median": float(np.median(ft)),
            "frac_zero": float((ft <= 1e-6).mean()),
            "frac_one": float((ft >= 1.0 - 1e-6).mean()),
        }
        p_rgb[vid] = np.asarray(seg.window_head_probabilities(new_rgb, v_grid, device), dtype=np.float64)
        p_dino[vid] = np.asarray(hand.probabilities(new_dino["dino"], inputs(v_grid, "dino"), device), dtype=np.float64)
        p_hand[vid] = np.asarray(hand.probabilities(new_dino["dinohand"], x_hand, device), dtype=np.float64)
        p_tcn[vid] = np.asarray(predict_mstcn2(v_grid), dtype=np.float64)

    print(f"[INFER] cached forward pass done in {time.monotonic() - started:.1f}s", flush=True)

    t_head = ablate.HEAD_TEMPERATURE
    head_mixes: dict[str, dict[str, np.ndarray]] = {
        "mix_42_29_29": {
            vid: sharpen(0.42 * p_rgb[vid] + 0.29 * p_dino[vid] + 0.29 * p_hand[vid], t_head)
            for vid in dev_ids
        },
        "mix_20_65_15": {
            vid: sharpen(0.20 * p_rgb[vid] + 0.65 * p_dino[vid] + 0.15 * p_hand[vid], t_head)
            for vid in dev_ids
        },
        "mix_20_gated": {
            vid: sharpen(
                0.20 * p_rgb[vid]
                + (0.80 - 0.15 * f_hand[vid])[:, None] * p_dino[vid]
                + (0.15 * f_hand[vid])[:, None] * p_hand[vid],
                t_head,
            )
            for vid in dev_ids
        },
    }
    tcn_maps = {
        "tcn_t10": (ablate.W_MSTCN2, 1.0, {vid: ablate.temper_probs(p_tcn[vid], 1.0) for vid in dev_ids}),
        "tcn_t15": (ablate.W_MSTCN2, 1.5, {vid: ablate.temper_probs(p_tcn[vid], 1.5) for vid in dev_ids}),
        "heads_only": (0.0, None, None),
    }

    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})

    def decode_vit(probs: np.ndarray, times: np.ndarray, proto: dict[str, Any], _allowed: list[str]):
        return tve.viterbi_protocol_decode(
            probs, times, semantic.ACTIONS, proto, return_states=True, **ablate.VITERBI_PARAMS,
        )

    variant_order: list[str] = []
    variants_out: dict[str, Any] = {}
    for tcn_tag, (w_tcn, t_tcn, tcn_map) in tcn_maps.items():
        for mix_name, h_map in head_mixes.items():
            name = f"{mix_name}+{tcn_tag}"
            variant_order.append(name)
            probs_map = (
                h_map
                if tcn_map is None
                else {vid: (1.0 - w_tcn) * h_map[vid] + w_tcn * tcn_map[vid] for vid in dev_ids}
            )
            dev_m, _ = ablate.evaluate_split_full(
                dev_all, probs_map, pred_times, actions=semantic.ACTIONS,
                decode_fn=decode_vit, protocol=protocol, allowed=allowed,
            )
            sb_m, _ = ablate.evaluate_split_full(
                suite_b, probs_map, pred_times, actions=semantic.ACTIONS,
                decode_fn=decode_vit, protocol=protocol, allowed=allowed,
            )
            variants_out[name] = {
                "spec": {"head_mix": mix_name, "tcn_mode": tcn_tag, "w_mstcn2": w_tcn, "t_tcn": t_tcn},
                "metrics": {"dev_all": dev_m, "suite_b": sb_m},
                "margins": {
                    "dev_all": ablate.compute_margin_stats(dev_all, probs_map, pred_times, semantic.ACTIONS),
                    "suite_b": ablate.compute_margin_stats(suite_b, probs_map, pred_times, semantic.ACTIONS),
                },
            }

    report = {
        "schema_version": 1,
        "models": {"heads_dir": str(args.heads_dir.resolve()), "mstcn2_dir": str(args.mstcn2_dir.resolve())},
        "datasets": {"suite_a": [v["id"] for v in suite_a], "suite_b": [v["id"] for v in suite_b], "dev_all": dev_ids},
        "config": {
            "w_mstcn2": ablate.W_MSTCN2,
            "head_temperature": t_head,
            "viterbi_params": ablate.VITERBI_PARAMS,
        },
        "hand_present_stats": hand_stats,
        "variant_order": variant_order,
        "variants": variants_out,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    write_json_atomic(output_path, report)
    print_summary(report)
    print(f"\n[REPORT] saved to {output_path} ({report['elapsed_seconds']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
