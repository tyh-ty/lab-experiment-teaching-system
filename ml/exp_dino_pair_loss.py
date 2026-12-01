"""Controlled single-seed global-DINO head retrain with real-video adjust vs wire auxiliary pair loss.

Runs two matched seed-0 (seg.SEED + 0) global-DINO head trainings (9,690 steps, 65/35 real/sim
stratified sampling, real-only normalization stats):
  1. Control   (dino_ctrl_s0): L = L_multiclass
  2. Candidate (dino_pair_s0): L = L_multiclass + 0.25 * L_pair

Evaluates on dev_all (Suite A BV1do4y1f7vu + Suite B BV1dV411j7MN, BV1zL4y1j7oa) ONLY.
Strictly excludes blind-test-20261127-electricity.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from ablate_heads_tcn_2x2 import (
    DEFAULT_HEADS_DIR,
    DEFAULT_MERGED_ANNOTATIONS,
    DEFAULT_MERGED_FEATURES,
    DEFAULT_MSTCN2_DIR,
    DEFAULT_SUITE_A_ANNOTATIONS,
    EXPECTED_DEV_IDS,
    HEAD_TEMPERATURE,
    VITERBI_PARAMS,
    W_MSTCN2,
    compute_margin_stats,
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
from mstcn2_model import FrameFeatureStore
import predict_universal_video as served
import run_electricity_b3d100_mstcn2 as mstcn
import temporal_viterbi_eval as tve
import train_hand_context_model as hand
import train_temporal_segmentation as seg
import train_universal_action_model as tua
import train_universal_electricity_round as round_data

DEFAULT_OUTPUT_DIR = ROOT / "output/electricity-real13-b3d400-joint-strat65/exp_dino_pair_loss"
STEPS = 9690
BATCH_SIZE = 96
PAIR_PER_CLASS = 16
PAIR_WEIGHT = 0.25
STRATIFIED_REAL_RATIO = 0.65
SIM_WEIGHT = 0.35
INTERIOR_MARGIN_S = 1.0
SEED_INDEX = 0
SEED = seg.SEED + SEED_INDEX
HEAD_MIXES: dict[str, tuple[float, float, float]] = {
    "joint_42_29_29": (0.42, 0.29, 0.29),
    "joint_20_65_15": (0.20, 0.65, 0.15),
}


def build_pair_pool(
    train_videos: list[dict[str, Any]],
    public_train_ids: set[str],
    merged_annotations_path: Path,
    actions: list[str],
) -> tuple[dict[str, list[list[np.ndarray]]], dict[str, Any]]:
    """Build per-class -> per-video -> per-segment interior window index pools from real_train13."""
    ann = json.loads(merged_annotations_path.read_text(encoding="utf-8"))
    raw_by_vid = {Path(k).name: [(float(s), float(e), str(lbl)) for s, e, lbl in segs] for k, segs in ann["videos"].items()}
    pair_classes = ("adjust_instrument", "wire_connect")
    cls_to_idx = {c: actions.index(c) for c in pair_classes}

    pool: dict[str, list[list[np.ndarray]]] = {c: [] for c in pair_classes}
    stats: dict[str, Any] = {c: {"videos": 0, "segments": 0, "interior_segments": 0, "fallback_segments": 0, "windows": 0} for c in pair_classes}

    offset = 0
    for video in train_videos:
        n_win = len(video["labels"])
        vid = video["id"]
        if vid in public_train_ids:
            times = np.asarray(video["times"], dtype=np.float64)
            labels = np.asarray(video["labels"], dtype=np.int64)
            raw_segs = raw_by_vid[vid]
            n_segs = len(raw_segs)
            per_cls_segs: dict[str, list[np.ndarray]] = {c: [] for c in pair_classes}
            for seg_idx, (seg_start, seg_end, seg_label) in enumerate(raw_segs):
                if seg_label not in cls_to_idx:
                    continue
                in_time = (times >= seg_start) & (times <= seg_end if seg_idx == n_segs - 1 else times < seg_end)
                in_seg = np.flatnonzero(in_time & (labels == cls_to_idx[seg_label]))
                if len(in_seg) == 0:
                    continue
                t_seg = times[in_seg]
                interior = in_seg[np.minimum(t_seg - seg_start, seg_end - t_seg) > INTERIOR_MARGIN_S]
                if len(interior) > 0 and (seg_end - seg_start) > 2.0 * INTERIOR_MARGIN_S:
                    chosen = interior + offset
                    stats[seg_label]["interior_segments"] += 1
                else:
                    chosen = in_seg + offset
                    stats[seg_label]["fallback_segments"] += 1
                per_cls_segs[seg_label].append(chosen.astype(np.int64))
                stats[seg_label]["segments"] += 1
                stats[seg_label]["windows"] += int(len(chosen))
            for c in pair_classes:
                if per_cls_segs[c]:
                    pool[c].append(per_cls_segs[c])
                    stats[c]["videos"] += 1
        offset += n_win

    for c in pair_classes:
        if not pool[c]:
            raise ValueError(f"Empty pair pool for class {c}")
    return pool, stats


def sample_pair_batch(
    pool: dict[str, list[list[np.ndarray]]],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw 16 adjust_instrument + 16 wire_connect real windows (uniform video -> uniform segment -> uniform interior window)."""
    indices = np.empty(2 * PAIR_PER_CLASS, dtype=np.int64)
    targets = np.empty(2 * PAIR_PER_CLASS, dtype=np.int64)
    pos = 0
    for cls_target, cls_name in enumerate(("adjust_instrument", "wire_connect")):
        vid_list = pool[cls_name]
        n_vids = len(vid_list)
        for _ in range(PAIR_PER_CLASS):
            segs = vid_list[int(rng.integers(n_vids))]
            win_arr = segs[int(rng.integers(len(segs)))]
            indices[pos] = int(win_arr[int(rng.integers(len(win_arr)))])
            targets[pos] = cls_target
            pos += 1
    return indices, targets


def train_dino_head(
    x_t: torch.Tensor,
    y_t: torch.Tensor,
    weights: np.ndarray,
    n_classes: int,
    device: torch.device,
    *,
    pair_weight: float,
    pair_pool: dict[str, list[list[np.ndarray]]] | None,
    idx_adj: int,
    idx_wire: int,
) -> tuple[tua.UniversalActionModel, dict[str, Any]]:
    """Train one seed-0 global-DINO head for 9,690 steps matching tua.fit exactly."""
    t0 = time.monotonic()
    torch.manual_seed(SEED)
    mc_rng = np.random.default_rng(SEED)
    pair_rng = np.random.default_rng(SEED + 100003)

    model = tua.UniversalActionModel(int(x_t.shape[1]), {round_data.semantic.NAME: n_classes}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=tua.CONFIG["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=STEPS)

    n_total = len(weights)
    pair_cols = torch.tensor([idx_adj, idx_wire], dtype=torch.long, device=device)
    mc_sum, pair_sum = 0.0, 0.0
    tail_n = 500
    tail_mc, tail_pair = 0.0, 0.0

    model.train()
    for step in range(STEPS):
        picks = torch.from_numpy(mc_rng.choice(n_total, BATCH_SIZE, p=weights)).to(device)
        loss_mc = F.cross_entropy(model(x_t[picks], round_data.semantic.NAME), y_t[picks], label_smoothing=0.1)
        if pair_weight > 0.0 and pair_pool is not None:
            p_idx, p_tgt = sample_pair_batch(pair_pool, pair_rng)
            p_logits = model(x_t[torch.from_numpy(p_idx).to(device)], round_data.semantic.NAME).index_select(1, pair_cols)
            loss_pair = F.cross_entropy(p_logits, torch.from_numpy(p_tgt).to(device))
            loss = loss_mc + pair_weight * loss_pair
            lp = float(loss_pair.item())
        else:
            loss = loss_mc
            lp = 0.0
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()

        lm = float(loss_mc.item())
        mc_sum += lm
        pair_sum += lp
        if step >= STEPS - tail_n:
            tail_mc += lm
            tail_pair += lp

    elapsed = time.monotonic() - t0
    return model.eval(), {
        "seed": SEED,
        "steps": STEPS,
        "pair_weight": pair_weight,
        "mean_loss_mc": mc_sum / STEPS,
        "mean_loss_pair": pair_sum / STEPS,
        "tail500_loss_mc": tail_mc / tail_n,
        "tail500_loss_pair": tail_pair / tail_n,
        "elapsed_seconds": round(elapsed, 2),
    }


def check_screening_bar(ctrl: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Codex's screening bar comparing candidate vs control."""
    sb_adj_d = cand["suite_b"]["adjust_instrument"]["f1"] - ctrl["suite_b"]["adjust_instrument"]["f1"]
    bv1dv_c = ctrl["dev_all"]["per_video"]["BV1dV411j7MN"]
    bv1dv_p = cand["dev_all"]["per_video"]["BV1dV411j7MN"]
    bv1dv_adj_d = bv1dv_p["adjust_instrument"]["f1"] - bv1dv_c["adjust_instrument"]["f1"]
    bv1dv_a2w_d = bv1dv_p["adjust_to_wire"] - bv1dv_c["adjust_to_wire"]
    sa_adj_d = (
        cand["dev_all"]["per_video"]["BV1do4y1f7vu"]["adjust_instrument"]["f1"]
        - ctrl["dev_all"]["per_video"]["BV1do4y1f7vu"]["adjust_instrument"]["f1"]
    )
    dev_wire_d = cand["dev_all"]["wire_connect"]["f1"] - ctrl["dev_all"]["wire_connect"]["f1"]
    dev_f150_d = cand["dev_all"]["f1@0.50"] - ctrl["dev_all"]["f1@0.50"]

    checks = {
        "suite_b_adj_f1_ge_3pp": {"delta": sb_adj_d, "passed": sb_adj_d >= 0.03},
        "bv1dv_adj_f1_ge_5pp": {"delta": bv1dv_adj_d, "passed": bv1dv_adj_d >= 0.05},
        "bv1dv_fewer_a2w": {"delta": bv1dv_a2w_d, "passed": bv1dv_a2w_d < 0},
        "suite_a_adj_f1_reg_le_2pp": {"delta": sa_adj_d, "passed": sa_adj_d >= -0.02},
        "dev_all_wire_f1_reg_le_2pp": {"delta": dev_wire_d, "passed": dev_wire_d >= -0.02},
        "dev_all_f1_50_reg_le_2pp": {"delta": dev_f150_d, "passed": dev_f150_d >= -0.02},
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def _fmt_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"{label:28} {m['window_acc']:7.2%} {m['macro_f1']:7.2%} {m['f1@0.25']:7.2%} {m['f1@0.50']:7.2%} "
        f"{m['adjust_instrument']['f1']:7.2%} {m['wire_connect']['f1']:7.2%} "
        f"{m['adjust_to_wire']:6d} {m['wire_to_adjust']:6d}"
    )


def print_summary(results: dict[str, Any], screening: dict[str, Any]) -> None:
    hdr = f"{'Variant':28} {'WinAcc':>7} {'MacF1':>7} {'F1@.25':>7} {'F1@.50':>7} {'AdjF1':>7} {'WireF1':>7} {'A->W':>6} {'W->A':>6}"
    for split in ("dev_all", "suite_b"):
        print(f"\n=== {split.upper()} (Viterbi s=2.0, o=1.0) ===")
        print(hdr)
        for setup in ("dino_only", "joint_42_29_29", "joint_20_65_15"):
            for arm in ("ctrl", "pair"):
                print(_fmt_row(f"{setup} [{arm}]", results[setup][arm][split]))

    print("\n=== PER-VIDEO (Viterbi s=2.0, o=1.0) ===")
    for vid in EXPECTED_DEV_IDS:
        print(f"\n-- {vid} --")
        print(hdr)
        for setup in ("dino_only", "joint_42_29_29", "joint_20_65_15"):
            for arm in ("ctrl", "pair"):
                print(_fmt_row(f"{setup} [{arm}]", results[setup][arm]["dev_all"]["per_video"][vid]))

    print("\n=== PRE-DECODE MARGINS (log p_adj - log p_wire, median / frac>0) ===")
    print(f"{'Variant':28} {'AdjInt(all)':>16} {'AdjInt(dV41)':>16} {'AdjInt(zL4y)':>16} {'WireInt(all)':>16}")
    for setup in ("dino_only", "joint_42_29_29", "joint_20_65_15"):
        for arm in ("ctrl", "pair"):
            mg = results[setup][arm]["margins"]
            cells = [
                mg["aggregate"]["adjust_interior"],
                mg["per_video"]["BV1dV411j7MN"]["adjust_interior"],
                mg["per_video"]["BV1zL4y1j7oa"]["adjust_interior"],
                mg["aggregate"]["wire_interior"],
            ]
            s = " ".join(f"{c['median']:+6.2f}/{c['frac_gt_0']:5.1%}" if c["count"] else f"{'n/a':>16}" for c in cells)
            print(f"{setup + ' [' + arm + ']':28} {s}")

    print("\n=== CODEX SCREENING BAR (pair vs ctrl) ===")
    for setup in ("dino_only", "joint_42_29_29", "joint_20_65_15"):
        sc = screening[setup]
        c = sc["checks"]
        verdict = "PASS" if sc["passed"] else "FAIL"
        print(
            f"{setup:16} [{verdict}] | "
            f"SB_AdjF1={c['suite_b_adj_f1_ge_3pp']['delta']:+6.2%}({'OK' if c['suite_b_adj_f1_ge_3pp']['passed'] else 'NO'}) "
            f"dV_AdjF1={c['bv1dv_adj_f1_ge_5pp']['delta']:+6.2%}({'OK' if c['bv1dv_adj_f1_ge_5pp']['passed'] else 'NO'}) "
            f"dV_A2W={c['bv1dv_fewer_a2w']['delta']:+4d}({'OK' if c['bv1dv_fewer_a2w']['passed'] else 'NO'}) "
            f"SA_AdjF1={c['suite_a_adj_f1_reg_le_2pp']['delta']:+6.2%}({'OK' if c['suite_a_adj_f1_reg_le_2pp']['passed'] else 'NO'}) "
            f"DevWireF1={c['dev_all_wire_f1_reg_le_2pp']['delta']:+6.2%}({'OK' if c['dev_all_wire_f1_reg_le_2pp']['passed'] else 'NO'}) "
            f"DevF1@50={c['dev_all_f1_50_reg_le_2pp']['delta']:+6.2%}({'OK' if c['dev_all_f1_50_reg_le_2pp']['passed'] else 'NO'})"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merged-annotations", type=Path, default=DEFAULT_MERGED_ANNOTATIONS)
    p.add_argument("--merged-features", type=Path, default=DEFAULT_MERGED_FEATURES)
    p.add_argument("--suite-a-annotations", type=Path, default=DEFAULT_SUITE_A_ANNOTATIONS)
    p.add_argument("--sim-dir", type=Path, default=mstcn.DEFAULT_SIM_DIR)
    p.add_argument("--sim-features", type=Path, default=mstcn.DEFAULT_SIM_FEATURES)
    p.add_argument("--heads-dir", type=Path, default=DEFAULT_HEADS_DIR)
    p.add_argument("--mstcn2-dir", type=Path, default=DEFAULT_MSTCN2_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    assert_not_blind_test(
        args.merged_annotations, args.merged_features, args.suite_a_annotations, args.output_dir
    )
    out_dir = args.output_dir.resolve()
    if any(out_dir.is_relative_to(ROOT / p) for p in ("backend/models", "ml/config")):
        raise ValueError("--output-dir must be outside backend/models and ml/config")
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    semantic = round_data.semantic
    actions = semantic.ACTIONS
    idx_adj, idx_wire = actions.index("adjust_instrument"), actions.index("wire_connect")

    # 1. Load exact training dataset (frozen74 + public_train13 + sim400)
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
    sim_sources = {v["source"] for v in sim}
    public_train_ids = {v["id"] for v in public_train}

    train_inputs = round_data.DinoInputs()
    train_inputs.add_many(frozen_train, round_data.FROZEN_DINO_FEATURES)
    train_inputs.add_many(public_train, args.merged_features / "dino")
    train_inputs.add_many(sim, args.sim_features / "dino")

    x_train = np.concatenate([train_inputs(v, "dino") for v in train_videos])
    y_train = np.concatenate([v["labels"] for v in train_videos]).astype(np.int64, copy=False)
    sources = np.concatenate([np.full(len(v["labels"]), v["source"]) for v in train_videos])
    is_real = ~np.isin(sources, list(sim_sources))
    mean = x_train[is_real].mean(0)
    std = x_train[is_real].std(0) + 1e-6
    weights = round_data._fast_balanced_weights(
        y_train, sources, sim_sources=sim_sources, sim_weight=SIM_WEIGHT, stratified_real_ratio=STRATIFIED_REAL_RATIO
    )
    pair_pool, pool_stats = build_pair_pool(train_videos, public_train_ids, args.merged_annotations, actions)
    print(
        f"[DATA] device={device} frozen={len(frozen_train)} real_train13={len(public_train)} sim={len(sim)} "
        f"windows={len(y_train)} dim={x_train.shape[1]} pair_pool={pool_stats}",
        flush=True,
    )

    x_t = torch.from_numpy((x_train - mean) / std).to(device)
    y_t = torch.from_numpy(y_train).to(device)
    del x_train

    # 2. Train matched Control (dino_ctrl_s0) and Candidate (dino_pair_s0)
    ctrl_model, ctrl_train_info = train_dino_head(
        x_t, y_t, weights, len(actions), device, pair_weight=0.0, pair_pool=None, idx_adj=idx_adj, idx_wire=idx_wire
    )
    print(f"[TRAIN] dino_ctrl_s0 {ctrl_train_info}", flush=True)
    pair_model, pair_train_info = train_dino_head(
        x_t, y_t, weights, len(actions), device, pair_weight=PAIR_WEIGHT, pair_pool=pair_pool, idx_adj=idx_adj, idx_wire=idx_wire
    )
    print(f"[TRAIN] dino_pair_s0 {pair_train_info}", flush=True)
    del x_t, y_t

    # Save checkpoints + real-only norm stats
    np.savez_compressed(out_dir / "dino_norm_stats.npz", mean=mean, std=std)
    for name, mdl, info in (("dino_ctrl_s0", ctrl_model, ctrl_train_info), ("dino_pair_s0", pair_model, pair_train_info)):
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in mdl.state_dict().items()},
                "actions": actions,
                "config": tua.CONFIG,
                "train_info": info,
                "stratified_real_ratio": STRATIFIED_REAL_RATIO,
                "real_only_stats": True,
            },
            out_dir / f"{name}.pt",
        )

    # 3. Load dev_all (Suite A + Suite B, stride=1 with raw_segments) + frozen seed-0 RGB/dinohand + 5-seed MS-TCN++
    suite_a = [load_suite_a_video(args.suite_a_annotations, device)]
    _t13_s1, suite_b = load_merged_electricity_videos(args.merged_annotations, args.merged_features, device)
    dev_all = suite_a + suite_b
    dev_ids = [v["id"] for v in dev_all]
    if set(dev_ids) != set(EXPECTED_DEV_IDS):
        raise ValueError(f"Expected dev_all {EXPECTED_DEV_IDS}, got {dev_ids}")

    candidate_cfg = joint_eval.load_mstcn2_config(args.mstcn2_dir)
    joint_eval.check_head_files(args.heads_dir)
    eval_inputs = round_data.DinoInputs()
    eval_inputs.add_many(suite_a, round_data.FROZEN_DINO_FEATURES)
    eval_inputs.add_many(suite_b, args.merged_features / "dino")
    store = FrameFeatureStore(candidate_cfg["feature_set"], round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_a, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(store, suite_b, args.merged_features / "dino")

    rgb_members, rgb_actions = round_data.load_members(args.heads_dir / "universal-v3", device)
    if rgb_actions != actions:
        raise ValueError("RGB head action vocabulary mismatch")
    dino_ref_s0 = [round_data.load_arm(args.heads_dir / "dino-candidate", "dino", device)[SEED_INDEX]]
    rgb_s0 = [rgb_members[SEED_INDEX]]
    dinohand_s0 = [round_data.load_arm(args.heads_dir / "dino-candidate", "dinohand", device)[SEED_INDEX]]
    predict_mstcn2 = joint_eval.make_tcn_predictor(args.mstcn2_dir, candidate_cfg, store, device)

    pred_times_by_vid: dict[str, np.ndarray] = {}
    p_rgb, p_dh, p_tcn = {}, {}, {}
    p_dino = {"ctrl": {}, "pair": {}}
    max_ctrl_vs_ref_diff = 0.0
    for video in dev_all:
        vid = video["id"]
        pt = served.window_times(len(video["rgb"]))
        pred_times_by_vid[vid] = pt
        v_grid = {**video, "times": pt}
        x_dino = eval_inputs(v_grid, "dino")
        p_rgb[vid] = np.asarray(seg.window_head_probabilities(rgb_s0, v_grid, device), dtype=np.float64)
        p_dh[vid] = np.asarray(hand.probabilities(dinohand_s0, eval_inputs(v_grid, "dinohand"), device), dtype=np.float64)
        p_tcn[vid] = np.asarray(predict_mstcn2(v_grid), dtype=np.float64)
        p_dino["ctrl"][vid] = np.asarray(hand.probabilities([(ctrl_model, mean, std)], x_dino, device), dtype=np.float64)
        p_dino["pair"][vid] = np.asarray(hand.probabilities([(pair_model, mean, std)], x_dino, device), dtype=np.float64)
        p_ref = np.asarray(hand.probabilities(dino_ref_s0, x_dino, device), dtype=np.float64)
        max_ctrl_vs_ref_diff = max(max_ctrl_vs_ref_diff, float(np.max(np.abs(p_dino["ctrl"][vid] - p_ref))))
    print(f"[SANITY] max |p(dino_ctrl_s0) - p(saved dino-member-0)| = {max_ctrl_vs_ref_diff:.6f}", flush=True)

    # 4. Evaluate dino_only + joint (42/29/29 and 20/65/15) with Viterbi s=2.0, o=1.0
    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})

    def decode_viterbi(probs: np.ndarray, times: np.ndarray, proto: dict[str, Any], _allowed: list[str]):
        return tve.viterbi_protocol_decode(probs, times, actions, proto, return_states=True, **VITERBI_PARAMS)

    results: dict[str, dict[str, Any]] = {}
    for setup in ("dino_only", *HEAD_MIXES.keys()):
        results[setup] = {}
        for arm in ("ctrl", "pair"):
            if setup == "dino_only":
                probs_map = p_dino[arm]
            else:
                w_rgb, w_dino, w_dh = HEAD_MIXES[setup]
                probs_map = {
                    vid: (1.0 - W_MSTCN2) * sharpen(
                        w_rgb * p_rgb[vid] + w_dino * p_dino[arm][vid] + w_dh * p_dh[vid], HEAD_TEMPERATURE
                    ) + W_MSTCN2 * p_tcn[vid]
                    for vid in dev_ids
                }
            dev_m, _ = evaluate_split_full(
                dev_all, probs_map, pred_times_by_vid, actions=actions, decode_fn=decode_viterbi, protocol=protocol, allowed=allowed
            )
            sb_m, _ = evaluate_split_full(
                suite_b, probs_map, pred_times_by_vid, actions=actions, decode_fn=decode_viterbi, protocol=protocol, allowed=allowed
            )
            margins = compute_margin_stats(dev_all, probs_map, pred_times_by_vid, actions)
            results[setup][arm] = {"dev_all": dev_m, "suite_b": sb_m, "margins": margins}

    screening = {setup: check_screening_bar(results[setup]["ctrl"], results[setup]["pair"]) for setup in results}
    report = {
        "schema_version": 1,
        "config": {
            "seed": SEED,
            "steps": STEPS,
            "batch_size": BATCH_SIZE,
            "pair_per_class": PAIR_PER_CLASS,
            "pair_weight": PAIR_WEIGHT,
            "stratified_real_ratio": STRATIFIED_REAL_RATIO,
            "sim_weight": SIM_WEIGHT,
            "real_only_stats": True,
            "interior_margin_s": INTERIOR_MARGIN_S,
            "w_mstcn2": W_MSTCN2,
            "t_tcn": 1.0,
            "head_temperature": HEAD_TEMPERATURE,
            "head_mixes": HEAD_MIXES,
            "viterbi_params": VITERBI_PARAMS,
        },
        "pair_pool_stats": pool_stats,
        "training": {"dino_ctrl_s0": ctrl_train_info, "dino_pair_s0": pair_train_info},
        "sanity": {"max_abs_diff_ctrl_vs_saved_dino_s0": max_ctrl_vs_ref_diff},
        "datasets": {"dev_all": dev_ids, "suite_b": [v["id"] for v in suite_b], "real_train13": sorted(public_train_ids), "sim_count": len(sim)},
        "results": results,
        "screening_bar": screening,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    report_path = out_dir / "report.json"
    write_json_atomic(report_path, report)
    print_summary(results, screening)
    print(f"\n[REPORT] {report_path} (elapsed {report['elapsed_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
