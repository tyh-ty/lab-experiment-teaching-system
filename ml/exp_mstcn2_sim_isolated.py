"""Controlled single-seed MS-TCN++ sim-segment-isolated ablation on CUDA.

Matches `output/electricity-real13-b3d400-mstcn2-strat65/model-mstcn2-w035` (seed 0,
dino_hand_rgb, dropout=0.5, weight_decay=0.01, label_smoothing=0.1, real-only stats,
65/35 real/sim stratified sampling, sim_weight=0.35, 1200 steps) with ONE change:
each sim400 video is split into its intact ground-truth foreground action segments
and each segment is fed as a separate sequence so MS-TCN++ cannot observe synthetic
`wire_connect -> adjust_instrument -> read_instrument` transitions.

Evaluates ONLY on dev_all (BV1do4y1f7vu, BV1dV411j7MN, BV1zL4y1j7oa) and train13
(overfitting sanity check). Strictly excludes blind-test-20261127-electricity.json.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

from ablate_heads_tcn_2x2 import (
    DEFAULT_HEADS_DIR,
    DEFAULT_MERGED_ANNOTATIONS,
    DEFAULT_MERGED_FEATURES,
    DEFAULT_MSTCN2_DIR,
    DEFAULT_SUITE_A_ANNOTATIONS,
    EXPECTED_DEV_IDS,
    HEAD_TEMPERATURE,
    VITERBI_PARAMS,
    evaluate_split_full,
)
from calibrate_hand_context_model import sharpen
from diagnose_adjust_vs_wire import (
    assert_not_blind_test,
    load_merged_electricity_videos,
    load_suite_a_video,
    write_json_atomic,
)
import eval_electricity_b3d100_joint as joint_eval
from experiment_evaluation import build_protocol
from mstcn2_model import FrameFeatureStore, MSTCN2
import predict_universal_video as served
import run_electricity_b3d100_mstcn2 as mstcn
import temporal_viterbi_eval as tve
import train_hand_context_model as hand
import train_temporal_segmentation as seg
import train_universal_electricity_round as round_data

DEFAULT_OUTPUT_DIR = ROOT / "output/electricity-real13-b3d400-joint-strat65/exp_mstcn2_sim_isolated"
SEED_INDEX = 0
SEED = mstcn.SEED + SEED_INDEX
SIM_WEIGHT = 0.35
STRATIFIED_REAL_RATIO = 0.65
TRAIN_STEPS = mstcn.TRAIN_STEPS
VIDEOS_PER_STEP = mstcn.VIDEOS_PER_STEP
CROP_FRAMES = mstcn.CROP_FRAMES
W_TCN = 0.20
HEAD_WEIGHTS = (0.42, 0.29, 0.29)


def load_sim_segment_slices(
    sim_dir: Path,
    video_id: str,
    target: np.ndarray,
    actions: list[str],
    background_index: int,
) -> list[tuple[int, int, np.ndarray]]:
    """Split a sim video target into intact ground-truth foreground segment slices."""
    csv_path = sim_dir / video_id / "action_segments.csv"
    total_frames = len(target)
    slices: list[tuple[int, int, np.ndarray]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            label = (row.get("action_label") or "").strip() or (row.get("step_label") or "").strip()
            if not label or label == "background" or label not in actions:
                continue
            cls_idx = actions.index(label)
            if cls_idx == background_index:
                continue
            start_f = max(0, int(row["start_frame"]))
            end_f = min(total_frames, int(row["end_frame"]) + 1)
            if end_f <= start_f:
                continue
            seg_y = np.where(target[start_f:end_f] == cls_idx, cls_idx, -1).astype(np.int64)
            if np.any(seg_y >= 0):
                slices.append((start_f, end_f, seg_y))
    return slices


def fit_mstcn2_sim_isolated(
    videos: list[dict[str, Any]],
    actions: list[str],
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    feature_store: FrameFeatureStore,
    sim_dir: Path,
    sim_ids: set[str],
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict[str, Any]]:
    """Train single-seed MS-TCN++ matching baseline exactly, but isolating sim segments."""
    t0 = time.monotonic()
    background_index = actions.index("background")
    classes = len(actions)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    centered = [feature_store.get(v["rgb"]) for v in videos]
    width = centered[0].shape[1]
    targets = [seg.frame_labels(v) for v in videos]
    is_sim_flags = [v["id"] in sim_ids for v in videos]

    mean, std, class_weight_np = mstcn.compute_training_stats(
        centered,
        targets,
        is_sim_flags,
        feature_store=feature_store,
        classes=classes,
        sim_weight=SIM_WEIGHT,
        background_index=background_index,
        real_only_stats=True,
    )
    inputs = [torch.from_numpy((x - mean) / std).T.to(device) for x in centered]
    class_weight = torch.from_numpy(class_weight_np).to(device)

    labelled: list[np.ndarray] = []
    sim_segments: dict[int, list[tuple[int, int, np.ndarray]]] = {}
    for idx, (video, target, is_sim) in enumerate(zip(videos, targets, is_sim_flags, strict=True)):
        if is_sim:
            segs = load_sim_segment_slices(sim_dir, video["id"], target, actions, background_index)
            sim_segments[idx] = segs
            labelled.append(np.flatnonzero((target >= 0) & (target != background_index)) if segs else np.zeros(0, dtype=np.int64))
        else:
            labelled.append(np.flatnonzero(target >= 0))

    active_indices = [i for i, pos in enumerate(labelled) if len(pos) > 0]
    real_active = [i for i in active_indices if not is_sim_flags[i]]
    sim_active = [i for i in active_indices if is_sim_flags[i]]

    model = MSTCN2(width, classes, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-4, total_steps=TRAIN_STEPS)
    model.train()

    real_draws = sim_draws = sim_seg_forwards = 0
    real_sup_frames = sim_sup_frames = 0

    for step in range(TRAIN_STEPS):
        optimizer.zero_grad()
        chosen = mstcn.sample_training_batch(
            rng,
            active_indices=active_indices,
            real_active=real_active,
            sim_active=sim_active,
            step=step,
            batch_size=VIDEOS_PER_STEP,
            stratified_real_ratio=STRATIFIED_REAL_RATIO,
        )
        for index in chosen:
            idx = int(index)
            if not is_sim_flags[idx]:
                real_draws += 1
                center = int(rng.choice(labelled[idx]))
                start = max(0, center - int(rng.integers(CROP_FRAMES)))
                x = inputs[idx][:, start:start + CROP_FRAMES][None]
                y_np = targets[idx][start:start + CROP_FRAMES]
                real_sup_frames += int(np.sum(y_np >= 0))
                y = torch.from_numpy(y_np)[None].to(device)
                loss = mstcn.sim_foreground_segmentation_loss(
                    model(x), y, class_weight, is_sim=False, sim_weight=SIM_WEIGHT, background_index=background_index
                )
                (loss / VIDEOS_PER_STEP).backward()
            else:
                sim_draws += 1
                segs = sim_segments[idx]
                seg_counts = [int(np.sum(sy >= 0)) for _, _, sy in segs]
                total_fg = sum(seg_counts)
                if total_fg <= 0:
                    continue
                sim_sup_frames += total_fg
                # Feed each intact ground-truth foreground segment as its own sequence;
                # frame-weighted sum matches baseline's full-video supervised frame exposure & loss scale.
                for (s_f, e_f, seg_y), n_fg in zip(segs, seg_counts, strict=True):
                    if n_fg <= 0:
                        continue
                    sim_seg_forwards += 1
                    x_seg = inputs[idx][:, s_f:e_f][None]
                    y_seg = torch.from_numpy(seg_y)[None].to(device)
                    seg_loss = mstcn.sim_foreground_segmentation_loss(
                        model(x_seg), y_seg, class_weight, is_sim=True, sim_weight=SIM_WEIGHT, background_index=background_index
                    )
                    (seg_loss * (n_fg / total_fg) / VIDEOS_PER_STEP).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()

    stats = {
        "seed": seed,
        "train_steps": TRAIN_STEPS,
        "real_draws": real_draws,
        "sim_draws": sim_draws,
        "sim_segment_forwards": sim_seg_forwards,
        "real_supervised_frames": real_sup_frames,
        "sim_supervised_frames": sim_sup_frames,
        "total_sim_segments_pool": sum(len(v) for v in sim_segments.values()),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    return model.eval(), mean, std, stats


def predict_tcn_member(
    member: tuple[nn.Module, np.ndarray, np.ndarray],
    video: dict[str, Any],
    store: FrameFeatureStore,
    device: torch.device,
) -> np.ndarray:
    rgb = video["rgb"]
    frame_probs = seg.segment_probabilities([member], rgb, device, feature_store=store)
    return np.asarray(frame_probs[seg.window_frames(video["times"], len(rgb))], dtype=np.float64)


def check_advancement_bar(heads: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Check Codex's advancement bar comparing new_tcn_iso_s0 (w=0.20) vs heads_only (w=0.0)."""
    dev_f150_d = cand["dev_all"]["f1@0.50"] - heads["dev_all"]["f1@0.50"]
    sb_adj_d = cand["suite_b"]["adjust_instrument"]["f1"] - heads["suite_b"]["adjust_instrument"]["f1"]
    sb_wire_d = cand["suite_b"]["wire_connect"]["f1"] - heads["suite_b"]["wire_connect"]["f1"]
    bv1dv_a2w_c = cand["dev_all"]["per_video"]["BV1dV411j7MN"]["adjust_to_wire"]
    bv1dv_a2w_h = heads["dev_all"]["per_video"]["BV1dV411j7MN"]["adjust_to_wire"]
    checks = {
        "dev_all_f1_50_ge_heads_plus_2pp": {"delta": dev_f150_d, "passed": dev_f150_d >= 0.02},
        "suite_b_adj_f1_within_1pp": {"delta": sb_adj_d, "passed": sb_adj_d >= -0.01},
        "suite_b_wire_f1_within_1pp": {"delta": sb_wire_d, "passed": sb_wire_d >= -0.01},
        "bv1dv_a2w_le_heads": {"candidate": bv1dv_a2w_c, "heads_only": bv1dv_a2w_h, "delta": bv1dv_a2w_c - bv1dv_a2w_h, "passed": bv1dv_a2w_c <= bv1dv_a2w_h},
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def _fmt_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"{label:24} {m['window_acc']:7.2%} {m['macro_f1']:7.2%} {m['f1@0.25']:7.2%} {m['f1@0.50']:7.2%} "
        f"{m['adjust_instrument']['f1']:7.2%} {m['wire_connect']['f1']:7.2%} "
        f"{m['adjust_to_wire']:6d} {m['wire_to_adjust']:6d}"
    )


def print_summary(results: dict[str, Any], tcn_only: dict[str, Any], bar: dict[str, Any]) -> None:
    hdr = f"{'Variant':24} {'WinAcc':>7} {'MacF1':>7} {'F1@.25':>7} {'F1@.50':>7} {'AdjF1':>7} {'WireF1':>7} {'A->W':>6} {'W->A':>6}"
    order = ("heads_only", "old_tcn_s0", "new_tcn_iso_s0")
    for split in ("dev_all", "suite_b"):
        print(f"\n=== {split.upper()} (42/29/29 5-seed heads T=0.9, w_tcn=0.20, Viterbi s=2.0 o=1.0) ===")
        print(hdr)
        for name in order:
            print(_fmt_row(name, results[name][split]))

    print("\n=== PER-VIDEO (dev_all) ===")
    for vid in EXPECTED_DEV_IDS:
        print(f"\n-- {vid} --")
        print(hdr)
        for name in order:
            print(_fmt_row(name, results[name]["dev_all"]["per_video"][vid]))

    print("\n=== TCN-ONLY (w=1.0) OVERFITTING CHECK: train13 vs dev_all ===")
    print(f"{'Model':20} {'TrainWinAcc':>11} {'DevWinAcc':>10} {'Gap':>8} {'TrainAdjF1':>11} {'DevAdjF1':>10} {'Gap':>8}")
    for name in ("old_tcn_s0", "new_tcn_iso_s0"):
        tr, dv = tcn_only[name]["train13"], tcn_only[name]["dev_all"]
        tw, dw = tr["window_acc"], dv["window_acc"]
        ta, da = tr["adjust_instrument"]["f1"], dv["adjust_instrument"]["f1"]
        print(f"{name:20} {tw:11.2%} {dw:10.2%} {tw - dw:+8.2%} {ta:11.2%} {da:10.2%} {ta - da:+8.2%}")

    c = bar["checks"]
    verdict = "PASS" if bar["passed"] else "FAIL"
    print(f"\n=== CODEX ADVANCEMENT BAR [{verdict}] (new_tcn_iso_s0 vs heads_only) ===")
    print(f"  dev_all F1@0.50 >= +2.0pp : {c['dev_all_f1_50_ge_heads_plus_2pp']['delta']:+6.2%} ({'OK' if c['dev_all_f1_50_ge_heads_plus_2pp']['passed'] else 'NO'})")
    print(f"  suite_b AdjF1 >= -1.0pp   : {c['suite_b_adj_f1_within_1pp']['delta']:+6.2%} ({'OK' if c['suite_b_adj_f1_within_1pp']['passed'] else 'NO'})")
    print(f"  suite_b WireF1 >= -1.0pp  : {c['suite_b_wire_f1_within_1pp']['delta']:+6.2%} ({'OK' if c['suite_b_wire_f1_within_1pp']['passed'] else 'NO'})")
    a2w = c["bv1dv_a2w_le_heads"]
    print(f"  BV1dV411j7MN A->W <= heads: {a2w['candidate']} vs {a2w['heads_only']} (delta={a2w['delta']:+d}) ({'OK' if a2w['passed'] else 'NO'})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merged-annotations", type=Path, default=DEFAULT_MERGED_ANNOTATIONS)
    p.add_argument("--merged-features", type=Path, default=DEFAULT_MERGED_FEATURES)
    p.add_argument("--suite-a-annotations", type=Path, default=DEFAULT_SUITE_A_ANNOTATIONS)
    p.add_argument("--sim-dir", type=Path, default=mstcn.DEFAULT_SIM_DIR)
    p.add_argument("--sim-features", type=Path, default=mstcn.DEFAULT_SIM_FEATURES)
    p.add_argument("--heads-dir", type=Path, default=DEFAULT_HEADS_DIR)
    p.add_argument("--mstcn2-dir", type=Path, default=DEFAULT_MSTCN2_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = p.parse_args(argv)

    assert_not_blind_test(args.merged_annotations, args.merged_features, args.suite_a_annotations, args.output_dir)
    out_dir = args.output_dir.resolve()
    if any(out_dir.is_relative_to(ROOT / d) for d in ("backend/models", "ml/config")):
        raise ValueError("--output-dir must be outside backend/models and ml/config")
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    semantic = round_data.semantic
    actions = semantic.ACTIONS
    old_cfg = joint_eval.load_mstcn2_config(args.mstcn2_dir)
    mstcn_cfg = {k: old_cfg[k] for k in ("hidden", "layers", "stages", "dropout")}
    feature_set = old_cfg["feature_set"]

    # 1. Load training data (frozen74 + public_train13 + sim400) matching baseline exactly
    backbone = round_data.LazyBackbone(semantic.BACKBONE, device)
    try:
        ann_train, annotated, pend_train, pendulum = round_data.load_frozen_dataset(backbone, device)
        public_train, public_holdout = round_data.load_new_electricity_dataset(
            args.merged_annotations, args.merged_features, backbone, device
        )
    finally:
        backbone.release()
    sim = round_data.load_sim_electricity_dataset(args.sim_dir, args.sim_features, device)
    frozen_train, frozen_test = ann_train + pend_train, annotated + pendulum
    joint_eval.validate_isolation(frozen_train, frozen_test, public_train, public_holdout, sim)
    train_videos = frozen_train + public_train + sim
    sim_ids = {v["id"] for v in sim}

    train_store = FrameFeatureStore(feature_set, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(train_store, frozen_train, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(train_store, public_train, args.merged_features / "dino")
    mstcn.register_videos_with_dino_dir(train_store, sim, args.sim_features / "dino")

    print(
        f"[START] device={device} seed={SEED} train_videos={len(train_videos)} "
        f"(frozen={len(frozen_train)}, real13={len(public_train)}, sim={len(sim)}) feature_set={feature_set}",
        flush=True,
    )

    # 2. Train single-seed sim-segment-isolated MS-TCN++ and save checkpoint + norm stats
    new_model, new_mean, new_std, train_stats = fit_mstcn2_sim_isolated(
        train_videos, actions, mstcn_cfg, device, SEED,
        feature_store=train_store, sim_dir=args.sim_dir, sim_ids=sim_ids,
    )
    mstcn.save_mstcn2_member(out_dir, SEED_INDEX, new_model, new_mean, new_std)
    write_json_atomic(out_dir / "config.json", {
        **{k: old_cfg[k] for k in ("actions", "arch", "feature_set", "sim_weight", "stratified_real_ratio", "real_only_stats", "train_steps")},
        **mstcn_cfg,
        "seed": SEED,
        "sim_segment_isolated": True,
        "train_videos": len(train_videos),
        "sim_videos": len(sim_ids),
    })
    print(f"[TRAIN] done {train_stats}", flush=True)
    new_member = (new_model, new_mean, new_std)
    old_member = mstcn.load_mstcn2_member(args.mstcn2_dir, SEED_INDEX, len(actions), old_cfg, device)

    # 3. Load eval sets: dev_all (Suite A + Suite B) and train13 (stride=1), strictly excluding blind test
    suite_a = [load_suite_a_video(args.suite_a_annotations, device)]
    train13_s1, suite_b = load_merged_electricity_videos(args.merged_annotations, args.merged_features, device)
    dev_all = suite_a + suite_b
    dev_ids = [v["id"] for v in dev_all]
    if set(dev_ids) != set(EXPECTED_DEV_IDS):
        raise ValueError(f"Expected dev_all {EXPECTED_DEV_IDS}, got {dev_ids}")

    eval_store = FrameFeatureStore(feature_set, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(eval_store, suite_a, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(eval_store, train13_s1 + suite_b, args.merged_features / "dino")

    eval_inputs = round_data.DinoInputs()
    eval_inputs.add_many(suite_a, round_data.FROZEN_DINO_FEATURES)
    eval_inputs.add_many(suite_b, args.merged_features / "dino")

    joint_eval.check_head_files(args.heads_dir)
    rgb_members, rgb_actions = round_data.load_members(args.heads_dir / "universal-v3", device)
    if rgb_actions != actions:
        raise ValueError("RGB head action vocabulary mismatch")
    dino_members = round_data.load_arm(args.heads_dir / "dino-candidate", "dino", device)
    dh_members = round_data.load_arm(args.heads_dir / "dino-candidate", "dinohand", device)

    w_rgb, w_dino, w_dh = HEAD_WEIGHTS
    pred_times: dict[str, np.ndarray] = {}
    p_heads: dict[str, np.ndarray] = {}
    p_old_tcn: dict[str, np.ndarray] = {}
    p_new_tcn: dict[str, np.ndarray] = {}

    for video in dev_all:
        vid = video["id"]
        pt = served.window_times(len(video["rgb"]))
        pred_times[vid] = pt
        v_grid = {**video, "times": pt}
        pr = np.asarray(seg.window_head_probabilities(rgb_members, v_grid, device), dtype=np.float64)
        pd = np.asarray(hand.probabilities(dino_members, eval_inputs(v_grid, "dino"), device), dtype=np.float64)
        ph = np.asarray(hand.probabilities(dh_members, eval_inputs(v_grid, "dinohand"), device), dtype=np.float64)
        p_heads[vid] = sharpen(w_rgb * pr + w_dino * pd + w_dh * ph, HEAD_TEMPERATURE)
        p_old_tcn[vid] = predict_tcn_member(old_member, v_grid, eval_store, device)
        p_new_tcn[vid] = predict_tcn_member(new_member, v_grid, eval_store, device)

    for video in train13_s1:
        vid = video["id"]
        pt = served.window_times(len(video["rgb"]))
        pred_times[vid] = pt
        v_grid = {**video, "times": pt}
        p_old_tcn[vid] = predict_tcn_member(old_member, v_grid, eval_store, device)
        p_new_tcn[vid] = predict_tcn_member(new_member, v_grid, eval_store, device)

    # 4. Viterbi decode and evaluate
    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})

    def decode_viterbi(probs: np.ndarray, times: np.ndarray, proto: dict[str, Any], _allowed: list[str]):
        return tve.viterbi_protocol_decode(probs, times, actions, proto, return_states=True, **VITERBI_PARAMS)

    variant_probs = {
        "heads_only": p_heads,
        "old_tcn_s0": {vid: (1.0 - W_TCN) * p_heads[vid] + W_TCN * p_old_tcn[vid] for vid in dev_ids},
        "new_tcn_iso_s0": {vid: (1.0 - W_TCN) * p_heads[vid] + W_TCN * p_new_tcn[vid] for vid in dev_ids},
    }
    results: dict[str, Any] = {}
    for name, probs_map in variant_probs.items():
        dev_m, _ = evaluate_split_full(dev_all, probs_map, pred_times, actions=actions, decode_fn=decode_viterbi, protocol=protocol, allowed=allowed)
        sb_m, _ = evaluate_split_full(suite_b, probs_map, pred_times, actions=actions, decode_fn=decode_viterbi, protocol=protocol, allowed=allowed)
        results[name] = {"dev_all": dev_m, "suite_b": sb_m}

    tcn_only: dict[str, Any] = {}
    for name, probs_map in (("old_tcn_s0", p_old_tcn), ("new_tcn_iso_s0", p_new_tcn)):
        tr_m, _ = evaluate_split_full(train13_s1, probs_map, pred_times, actions=actions, decode_fn=decode_viterbi, protocol=protocol, allowed=allowed)
        dv_m, _ = evaluate_split_full(dev_all, probs_map, pred_times, actions=actions, decode_fn=decode_viterbi, protocol=protocol, allowed=allowed)
        tcn_only[name] = {"train13": tr_m, "dev_all": dv_m}

    advancement_bar = check_advancement_bar(results["heads_only"], results["new_tcn_iso_s0"])
    report = {
        "schema_version": 1,
        "config": {
            "seed": SEED,
            "feature_set": feature_set,
            "mstcn2_config": mstcn_cfg,
            "sim_weight": SIM_WEIGHT,
            "stratified_real_ratio": STRATIFIED_REAL_RATIO,
            "real_only_stats": True,
            "sim_segment_isolated": True,
            "head_weights": HEAD_WEIGHTS,
            "head_temperature": HEAD_TEMPERATURE,
            "w_tcn": W_TCN,
            "viterbi_params": VITERBI_PARAMS,
        },
        "training": train_stats,
        "datasets": {"dev_all": dev_ids, "suite_b": [v["id"] for v in suite_b], "train13": [v["id"] for v in train13_s1], "sim_count": len(sim_ids)},
        "results": results,
        "tcn_only_overfit_check": tcn_only,
        "advancement_bar": advancement_bar,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    report_path = out_dir / "report.json"
    write_json_atomic(report_path, report)
    print_summary(results, tcn_only, advancement_bar)
    print(f"\n[REPORT] {report_path} (elapsed {report['elapsed_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
