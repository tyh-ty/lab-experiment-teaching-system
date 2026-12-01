"""Complete Codex's 3-step freeze and 1-shot blind replay for Real24 MS-TCN++ 5-seed ensemble.

Step 1: Train remaining 4 seeds (20261103..20261106) of Real24+Sim400 MS-TCN++ (dino_hand_rgb)
        into output/electricity-real24-b3d400-heads-strat65/mstcn2_5seed/ (resumable, copies
        existing member-0 from mstcn2_s0/).
Step 2: Run pre-blind development gate on dev_all5, suite_b, dev_confirm, and per-video
        BV1dV411j7MN for real13_heads_only, real24_heads_only, and real24_joint_w20.
        Record Codex's pre-blind dev gate verdict and frozen recipe metadata BEFORE Step 3.
Step 3: One-shot 4-row blind replay on ml/annotations/blind-test-20261127-electricity.json
        matching ml/eval_blind_test_electricity.py loader, window grid, and metrics.

Strictly read-only with respect to backend/models/, ml/config/, and existing checkpoints.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import ablate_heads_tcn_2x2 as ablate
import diagnose_adjust_vs_wire as diag
import eval_blind_test_electricity as blind_eval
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

# Paths
ANN_REAL24 = ROOT / "ml/annotations/electricity-public-20261127-real24-merged.json"
FEAT_REAL24 = ROOT / "output/electricity-public-20261127-real24-merged/features"
ANN_BLIND = ROOT / "ml/annotations/blind-test-20261127-electricity.json"
FEAT_BLIND = ROOT / "output/blind-test-20261127-electricity/features"

REAL13_HEADS_DIR = ROOT / "output/electricity-real13-b3d400-joint-strat65/heads"
REAL13_MSTCN2_DIR = ROOT / "output/electricity-real13-b3d400-mstcn2-strat65/model-mstcn2-w035"
REAL24_HEADS_DIR = ROOT / "output/electricity-real24-b3d400-heads-strat65/heads"
REAL24_MSTCN2_S0_DIR = ROOT / "output/electricity-real24-b3d400-heads-strat65/mstcn2_s0"
REAL24_MSTCN2_5SEED_DIR = ROOT / "output/electricity-real24-b3d400-heads-strat65/mstcn2_5seed"

PRE_BLIND_REPORT_PATH = REAL24_MSTCN2_5SEED_DIR / "pre_blind_dev_gate.json"
BLIND_REPLAY_REPORT_PATH = ROOT / "output/blind-test-20261127-electricity/blind_replay_real24_report.json"

# Frozen recipe hyperparameters
NUM_SEEDS = 5
SEEDS = tuple(mstcn.SEED + i for i in range(NUM_SEEDS))  # 20261102..20261106
FEATURE_SET = "dino_hand_rgb"
MSTCN2_CFG = dict(mstcn.DEFAULT_MSTCN2_CONFIG)  # hidden=128, layers=6, stages=1, dropout=0.5
SIM_WEIGHT = 0.35
STRATIFIED_REAL_RATIO = 0.65
TRAIN_STEPS = mstcn.TRAIN_STEPS  # 1200

HEAD_WEIGHTS = (0.42, 0.29, 0.29)
HEAD_TEMPERATURE = float(ablate.HEAD_TEMPERATURE)  # 0.9
W_REAL24_JOINT = 0.20
W_HIST_REAL13_JOINT = 0.50

VITERBI_O10 = dict(ablate.VITERBI_PARAMS)        # s=2.0, o=1.0, bg=0.5, conf=0.35, min_seg=1.0
VITERBI_O20 = dict(served.VITERBI_GATED_PARAMS)  # s=2.0, o=2.0, bg=0.5, conf=0.35, min_seg=1.0

ELECTRICITY_CLASSES = blind_eval.ELECTRICITY_CLASSES
EXPECTED_BLIND_VIDEOS = ("BV11acfzbEzf", "BV12B4y1z7q8", "BV12K4y1x7NJ", "BV1dz98B1EER", "BV1uD421M7Le")

# Historical sanity targets from output/blind-test-20261127-electricity/blind_report.json
HIST_WIN_ACC_TARGET = 0.7542458666066809
HIST_ADJ_F1_TARGET = 0.039247751430907606


def _member_files_exist(directory: Path, idx: int) -> bool:
    return (
        (directory / f"member-{idx}.safetensors").is_file()
        and (directory / f"member-{idx}-normalization.npz").is_file()
    )


def step1_train_5seed_mstcn2(device: torch.device) -> dict[str, Any]:
    """Copy member-0 from mstcn2_s0 and train any missing member-1..4 in mstcn2_5seed."""
    t0 = time.monotonic()
    diag.assert_not_blind_test(ANN_REAL24, FEAT_REAL24, REAL24_HEADS_DIR, REAL24_MSTCN2_5SEED_DIR)
    REAL24_MSTCN2_5SEED_DIR.mkdir(parents=True, exist_ok=True)
    actions = round_data.semantic.ACTIONS

    # Copy existing member-0 from mstcn2_s0 if not already present
    copied_m0 = False
    if not _member_files_exist(REAL24_MSTCN2_5SEED_DIR, 0):
        for fname in ("member-0.safetensors", "member-0-normalization.npz"):
            src = REAL24_MSTCN2_S0_DIR / fname
            if not src.is_file():
                raise FileNotFoundError(f"Missing source member-0 file: {src}")
            shutil.copy2(src, REAL24_MSTCN2_5SEED_DIR / fname)
        copied_m0 = True
        print(f"[STEP1] copied member-0 from {REAL24_MSTCN2_S0_DIR} -> {REAL24_MSTCN2_5SEED_DIR}", flush=True)
    else:
        print(f"[STEP1] member-0 already present in {REAL24_MSTCN2_5SEED_DIR}", flush=True)

    missing_indices = [i for i in range(NUM_SEEDS) if not _member_files_exist(REAL24_MSTCN2_5SEED_DIR, i)]
    cfg_path = REAL24_MSTCN2_5SEED_DIR / "config.json"

    per_seed_seconds: dict[str, float] = {}
    sim_video_ids: list[str] | None = None
    train_video_count = 498

    if missing_indices or not cfg_path.is_file():
        # Verify zero overlap with blind test before loading training pool
        ann = json.loads(ANN_REAL24.read_text(encoding="utf-8"))
        blind = json.loads(ANN_BLIND.read_text(encoding="utf-8"))
        blind_ids = set(blind.get("videos", {}).keys()) | set(blind.get("holdout", []))
        overlap = set(ann["videos"].keys()) & blind_ids
        if overlap:
            raise ValueError(f"Blind-test overlap detected: {sorted(overlap)}")

        backbone = round_data.LazyBackbone(round_data.semantic.BACKBONE, device)
        try:
            ann_train, annotated, pend_train, pendulum = round_data.load_frozen_dataset(backbone, device)
            public_train, public_non_train = round_data.load_new_electricity_dataset(
                ANN_REAL24, FEAT_REAL24, backbone, device,
            )
        finally:
            backbone.release()

        sim = round_data.load_sim_electricity_dataset(mstcn.DEFAULT_SIM_DIR, mstcn.DEFAULT_SIM_FEATURES, device)
        frozen_train, frozen_test = ann_train + pend_train, annotated + pendulum
        joint_eval.validate_isolation(frozen_train, frozen_test, public_train, public_non_train, sim)
        assert len(frozen_train) == 74 and len(public_train) == 24 and len(sim) == 400

        train_videos = frozen_train + public_train + sim
        train_video_count = len(train_videos)
        sim_video_ids = sorted(v["id"] for v in sim)
        sim_ids = set(sim_video_ids)

        if missing_indices:
            train_store = FrameFeatureStore(FEATURE_SET, round_data.FROZEN_DINO_FEATURES)
            mstcn.register_videos_with_dino_dir(train_store, frozen_train, round_data.FROZEN_DINO_FEATURES)
            mstcn.register_videos_with_dino_dir(train_store, public_train, FEAT_REAL24 / "dino")
            mstcn.register_videos_with_dino_dir(train_store, sim, mstcn.DEFAULT_SIM_FEATURES / "dino")

            for idx in missing_indices:
                seed = SEEDS[idx]
                print(
                    f"[STEP1] training member-{idx} (seed={seed}) on {device} | pool={len(train_videos)} "
                    f"(frozen=74, real24=24, sim=400) feat={FEATURE_SET} strat={STRATIFIED_REAL_RATIO} "
                    f"sim_w={SIM_WEIGHT} steps={TRAIN_STEPS}",
                    flush=True,
                )
                ts = time.monotonic()
                model, mean, std = mstcn.fit_mstcn2_joint(
                    train_videos,
                    len(actions),
                    MSTCN2_CFG,
                    device,
                    seed,
                    feature_store=train_store,
                    sim_ids=sim_ids,
                    sim_weight=SIM_WEIGHT,
                    train_steps=TRAIN_STEPS,
                    background_index=actions.index("background"),
                    stratified_real_ratio=STRATIFIED_REAL_RATIO,
                    real_only_stats=True,
                )
                sec = round(time.monotonic() - ts, 2)
                mstcn.save_mstcn2_member(REAL24_MSTCN2_5SEED_DIR, idx, model, mean, std)
                per_seed_seconds[f"member-{idx}"] = sec
                print(f"[STEP1] saved member-{idx} (seed={seed}) in {sec}s", flush=True)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # Write config.json matching output/electricity-real13-b3d400-mstcn2-strat65/model-mstcn2-w035/config.json
        config_payload = {
            "actions": actions,
            "arch": "mstcn2",
            "feature_set": FEATURE_SET,
            "base_head": "v3_dino_oof",
            "blend": W_REAL24_JOINT,
            "sim_weight": SIM_WEIGHT,
            "stratified_real_ratio": STRATIFIED_REAL_RATIO,
            "real_only_stats": True,
            "sim_videos": len(sim_video_ids),
            "sim_video_ids": sim_video_ids,
            "train_videos": train_video_count,
            "train_steps": TRAIN_STEPS,
            **MSTCN2_CFG,
        }
        diag.write_json_atomic(cfg_path, config_payload)
        print(f"[STEP1] wrote {cfg_path}", flush=True)
    else:
        print(f"[STEP1] all 5 members and config.json already present in {REAL24_MSTCN2_5SEED_DIR}", flush=True)

    # Validate the complete 5-seed ensemble directory
    validated_cfg = joint_eval.load_mstcn2_config(
        REAL24_MSTCN2_5SEED_DIR,
        sim_weight=SIM_WEIGHT,
        expected_sim_count=400,
        stratified_real_ratio=STRATIFIED_REAL_RATIO,
        real_only_stats=True,
    )
    return {
        "output_dir": str(REAL24_MSTCN2_5SEED_DIR.resolve()),
        "copied_member_0_from_s0": copied_m0,
        "trained_members": [f"member-{i}" for i in missing_indices],
        "seeds": list(SEEDS),
        "per_seed_seconds": per_seed_seconds,
        "train_videos": validated_cfg.get("train_videos", train_video_count),
        "sim_videos": validated_cfg.get("sim_videos", 400),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def load_real24_dev_stride1(device: torch.device) -> dict[str, list[dict[str, Any]]]:
    """Load dev splits (suite_a, suite_b, dev_confirm, dev_all5) with stride=1."""
    ann = json.loads(ANN_REAL24.read_text(encoding="utf-8"))
    blind = json.loads(ANN_BLIND.read_text(encoding="utf-8"))
    blind_ids = set(blind.get("videos", {}).keys()) | set(blind.get("holdout", []))
    overlap = set(ann["videos"].keys()) & blind_ids
    if overlap:
        raise ValueError(f"Blind-test overlap detected: {sorted(overlap)}")

    suite_a = [diag.load_suite_a_video(ablate.DEFAULT_SUITE_A_ANNOTATIONS, device)]
    suite_b: list[dict[str, Any]] = []
    dev_confirm: list[dict[str, Any]] = []
    with round_data.strict_rgb_cache(FEAT_REAL24 / "rgb"):
        for src_split, label_split, bucket in (("holdout", "suite_b", suite_b), ("dev_confirm", "dev_confirm", dev_confirm)):
            for bvid in ann["splits"][src_split]:
                segs = ann["videos"][bvid]
                frames_dir = ROOT / ann["root"] / bvid / "frames_5fps"
                v = round_data.semantic.segment_video(bvid, bvid, frames_dir, segs, None, device, stride=1)
                v["experiment"] = "electricity"
                v["raw_segments"] = [(float(s), float(e), str(lbl)) for s, e, lbl in segs]
                v["split"] = label_split
                bucket.append(v)
    return {
        "suite_a": suite_a,
        "suite_b": suite_b,
        "dev_confirm": dev_confirm,
        "dev_all5": suite_a + suite_b + dev_confirm,
    }


def make_heads_predictor(
    heads_dir: Path,
    dino_inputs: round_data.DinoInputs,
    device: torch.device,
) -> Callable[[dict[str, Any]], np.ndarray]:
    """Build cached 5-seed window-head predictor (42/29/29, T=0.9)."""
    joint_eval.check_head_files(heads_dir)
    rgb_m, actions = round_data.load_members(heads_dir / "universal-v3", device)
    if actions != round_data.semantic.ACTIONS:
        raise ValueError(f"{heads_dir}: action vocabulary mismatch")
    dino_m = round_data.load_arm(heads_dir / "dino-candidate", "dino", device)
    dh_m = round_data.load_arm(heads_dir / "dino-candidate", "dinohand", device)
    w_rgb, w_dino, w_dh = HEAD_WEIGHTS
    cache: dict[tuple, np.ndarray] = {}

    def predict(video: dict[str, Any]) -> np.ndarray:
        times = np.asarray(video["times"])
        key = (id(video["rgb"]), times.shape, times.dtype.str, times.tobytes())
        cached = cache.get(key)
        if cached is not None:
            return cached
        pr = np.asarray(seg.window_head_probabilities(rgb_m, video, device), dtype=np.float64)
        pd = np.asarray(hand.probabilities(dino_m, dino_inputs(video, "dino"), device), dtype=np.float64)
        ph = np.asarray(hand.probabilities(dh_m, dino_inputs(video, "dinohand"), device), dtype=np.float64)
        out = sharpen(w_rgb * pr + w_dino * pd + w_dh * ph, HEAD_TEMPERATURE)
        cache[key] = out
        return out

    return predict


def make_viterbi_decoder(
    actions: Sequence[str],
    viterbi_params: dict[str, float],
) -> Callable[[np.ndarray, np.ndarray, dict[str, Any], list[str]], tuple[list[dict[str, Any]], np.ndarray]]:
    def decode(probs: np.ndarray, times: np.ndarray, protocol: dict[str, Any], _allowed: list[str]):
        return tve.viterbi_protocol_decode(
            probs, times, actions, protocol, return_states=True, **viterbi_params,
        )
    return decode


def step2_pre_blind_dev_gate(device: torch.device, step1_info: dict[str, Any]) -> dict[str, Any]:
    """Evaluate dev_all5, suite_b, dev_confirm, BV1dV411j7MN and freeze pre-blind verdict."""
    t0 = time.monotonic()
    actions = round_data.semantic.ACTIONS
    dev_splits = load_real24_dev_stride1(device)
    dev_all5 = dev_splits["dev_all5"]

    eval_store = FrameFeatureStore(FEATURE_SET, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(eval_store, dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(
        eval_store, dev_splits["suite_b"] + dev_splits["dev_confirm"], FEAT_REAL24 / "dino",
    )

    eval_inputs = round_data.DinoInputs()
    eval_inputs.add_many(dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    eval_inputs.add_many(dev_splits["suite_b"] + dev_splits["dev_confirm"], FEAT_REAL24 / "dino")

    r13_heads = make_heads_predictor(REAL13_HEADS_DIR, eval_inputs, device)
    r24_heads = make_heads_predictor(REAL24_HEADS_DIR, eval_inputs, device)
    r24_tcn_cfg = joint_eval.load_mstcn2_config(REAL24_MSTCN2_5SEED_DIR)
    r24_tcn = joint_eval.make_tcn_predictor(REAL24_MSTCN2_5SEED_DIR, r24_tcn_cfg, eval_store, device)

    pred_times: dict[str, np.ndarray] = {}
    probs_by_model: dict[str, dict[str, np.ndarray]] = {
        "real13_heads_only": {},
        "real24_heads_only": {},
        "real24_joint_w20": {},
    }
    for v in dev_all5:
        vid = v["id"]
        pt = served.window_times(len(v["rgb"]))
        pred_times[vid] = pt
        vg = {**v, "times": pt}
        p13 = r13_heads(vg)
        p24 = r24_heads(vg)
        ptcn = np.asarray(r24_tcn(vg), dtype=np.float64)
        probs_by_model["real13_heads_only"][vid] = p13
        probs_by_model["real24_heads_only"][vid] = p24
        probs_by_model["real24_joint_w20"][vid] = (1.0 - W_REAL24_JOINT) * p24 + W_REAL24_JOINT * ptcn

    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})
    decode_o10 = make_viterbi_decoder(actions, VITERBI_O10)

    metrics: dict[str, dict[str, Any]] = {}
    for mname, pmap in probs_by_model.items():
        metrics[mname] = {
            sname: ablate.evaluate_split_full(
                svids, pmap, pred_times, actions=actions, decode_fn=decode_o10, protocol=protocol, allowed=allowed,
            )[0]
            for sname, svids in (
                ("dev_all5", dev_all5),
                ("suite_b", dev_splits["suite_b"]),
                ("dev_confirm", dev_splits["dev_confirm"]),
            )
        }

    # Codex's pre-blind dev gate verdict (real24_joint_w20 vs real24_heads_only)
    h_m = metrics["real24_heads_only"]
    j_m = metrics["real24_joint_w20"]
    d_f150 = float(j_m["dev_all5"]["f1@0.50"] - h_m["dev_all5"]["f1@0.50"])
    d_adj = float(j_m["suite_b"]["adjust_instrument"]["f1"] - h_m["suite_b"]["adjust_instrument"]["f1"])
    d_wire = float(j_m["suite_b"]["wire_connect"]["f1"] - h_m["suite_b"]["wire_connect"]["f1"])

    bv1_r13 = metrics["real13_heads_only"]["dev_all5"]["per_video"]["BV1dV411j7MN"]
    bv1_r24h = h_m["dev_all5"]["per_video"]["BV1dV411j7MN"]
    bv1_r24j = j_m["dev_all5"]["per_video"]["BV1dV411j7MN"]

    gate_checks = {
        "dev_all5_f1_50_ge_plus_2pp": {
            "real24_heads_only": float(h_m["dev_all5"]["f1@0.50"]),
            "real24_joint_w20": float(j_m["dev_all5"]["f1@0.50"]),
            "delta": d_f150,
            "threshold": 0.02,
            "passed": bool(d_f150 >= 0.02),
        },
        "suite_b_adj_f1_ge_minus_1pp": {
            "real24_heads_only": float(h_m["suite_b"]["adjust_instrument"]["f1"]),
            "real24_joint_w20": float(j_m["suite_b"]["adjust_instrument"]["f1"]),
            "delta": d_adj,
            "threshold": -0.01,
            "passed": bool(d_adj >= -0.01),
        },
        "suite_b_wire_f1_ge_minus_1pp": {
            "real24_heads_only": float(h_m["suite_b"]["wire_connect"]["f1"]),
            "real24_joint_w20": float(j_m["suite_b"]["wire_connect"]["f1"]),
            "delta": d_wire,
            "threshold": -0.01,
            "passed": bool(d_wire >= -0.01),
        },
    }
    dev_gate = {
        "verdict": "PASS" if all(c["passed"] for c in gate_checks.values()) else "FAIL",
        "passed": all(c["passed"] for c in gate_checks.values()),
        "checks": gate_checks,
        "bv1dv411j7mn_adjust_to_wire": {
            "real13_heads_only": int(bv1_r13["adjust_to_wire"]),
            "real24_heads_only": int(bv1_r24h["adjust_to_wire"]),
            "real24_joint_w20": int(bv1_r24j["adjust_to_wire"]),
            "delta_joint_vs_heads": int(bv1_r24j["adjust_to_wire"] - bv1_r24h["adjust_to_wire"]),
        },
    }

    frozen_recipe = {
        "frozen_before_blind_replay": True,
        "head_weights": {"rgb": HEAD_WEIGHTS[0], "dino": HEAD_WEIGHTS[1], "dinohand": HEAD_WEIGHTS[2]},
        "head_temperature": HEAD_TEMPERATURE,
        "delta_adjust": 0.0,
        "viterbi_params_o10": VITERBI_O10,
        "viterbi_params_o20_historical": VITERBI_O20,
        "checkpoints": {
            "real13_heads": str(REAL13_HEADS_DIR.resolve()),
            "real13_mstcn2": str(REAL13_MSTCN2_DIR.resolve()),
            "real24_heads": str(REAL24_HEADS_DIR.resolve()),
            "real24_mstcn2_5seed": str(REAL24_MSTCN2_5SEED_DIR.resolve()),
        },
        "blind_replay_rows": {
            "historical_real13_joint_w50_o20": {
                "heads": str(REAL13_HEADS_DIR.resolve()),
                "mstcn2": str(REAL13_MSTCN2_DIR.resolve()),
                "w_mstcn2": W_HIST_REAL13_JOINT,
                "viterbi_params": VITERBI_O20,
            },
            "real13_heads_only": {
                "heads": str(REAL13_HEADS_DIR.resolve()),
                "mstcn2": None,
                "w_mstcn2": 0.0,
                "viterbi_params": VITERBI_O10,
            },
            "real24_heads_only": {
                "heads": str(REAL24_HEADS_DIR.resolve()),
                "mstcn2": None,
                "w_mstcn2": 0.0,
                "viterbi_params": VITERBI_O10,
            },
            "real24_joint_w20": {
                "heads": str(REAL24_HEADS_DIR.resolve()),
                "mstcn2": str(REAL24_MSTCN2_5SEED_DIR.resolve()),
                "w_mstcn2": W_REAL24_JOINT,
                "viterbi_params": VITERBI_O10,
            },
        },
        "dev_gate_verdict": dev_gate["verdict"],
    }

    pre_blind_payload = {
        "schema_version": 1,
        "step1_training": step1_info,
        "splits": {k: [v["id"] for v in vs] for k, vs in dev_splits.items()},
        "metrics": metrics,
        "dev_gate": dev_gate,
        "frozen_recipe": frozen_recipe,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    # Persist pre-blind dev gate & frozen recipe BEFORE loading blind test
    diag.write_json_atomic(PRE_BLIND_REPORT_PATH, pre_blind_payload)
    print_step2_tables(pre_blind_payload)
    print(f"\n[STEP2] froze pre-blind dev gate ({dev_gate['verdict']}) -> {PRE_BLIND_REPORT_PATH}", flush=True)
    return pre_blind_payload


def _fmt_dev_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"{label:22} {m['window_acc']:7.2%} {m['macro_f1']:7.2%} {m['f1@0.25']:7.2%} {m['f1@0.50']:7.2%} "
        f"{m['edit_score']:7.2%} {m['adjust_instrument']['f1']:7.2%} {m['wire_connect']['f1']:7.2%} "
        f"{m['adjust_to_wire']:5d} {m['wire_to_adjust']:5d}"
    )


def print_step2_tables(pre_blind: dict[str, Any]) -> None:
    hdr = (
        f"{'Model':22} {'WinAcc':>7} {'MacF1':>7} {'F1@.25':>7} {'F1@.50':>7} "
        f"{'Edit':>7} {'AdjF1':>7} {'WireF1':>7} {'A->W':>5} {'W->A':>5}"
    )
    order = ("real13_heads_only", "real24_heads_only", "real24_joint_w20")
    metrics = pre_blind["metrics"]
    for split in ("dev_all5", "suite_b", "dev_confirm"):
        print(f"\n=== STEP 2 PRE-BLIND DEV GATE: {split.upper()} (42/29/29 T=0.9, delta=0.0, Viterbi s=2.0 o=1.0) ===", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in order:
            print(_fmt_dev_row(name, metrics[name][split]), flush=True)

    print("\n=== STEP 2 PER-VIDEO: BV1dV411j7MN ===", flush=True)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in order:
        print(_fmt_dev_row(name, metrics[name]["dev_all5"]["per_video"]["BV1dV411j7MN"]), flush=True)

    gate = pre_blind["dev_gate"]
    c = gate["checks"]
    bv = gate["bv1dv411j7mn_adjust_to_wire"]
    print(f"\n=== CODEX PRE-BLIND DEV GATE VERDICT: [{gate['verdict']}] ===", flush=True)
    print(
        f"  dev_all5 F1@0.50: {c['dev_all5_f1_50_ge_plus_2pp']['real24_heads_only']:.2%} -> "
        f"{c['dev_all5_f1_50_ge_plus_2pp']['real24_joint_w20']:.2%} "
        f"({c['dev_all5_f1_50_ge_plus_2pp']['delta']:+.2%}, bar >= +2.00%) "
        f"[{'PASS' if c['dev_all5_f1_50_ge_plus_2pp']['passed'] else 'FAIL'}]",
        flush=True,
    )
    print(
        f"  suite_b AdjF1   : {c['suite_b_adj_f1_ge_minus_1pp']['real24_heads_only']:.2%} -> "
        f"{c['suite_b_adj_f1_ge_minus_1pp']['real24_joint_w20']:.2%} "
        f"({c['suite_b_adj_f1_ge_minus_1pp']['delta']:+.2%}, bar >= -1.00%) "
        f"[{'PASS' if c['suite_b_adj_f1_ge_minus_1pp']['passed'] else 'FAIL'}]",
        flush=True,
    )
    print(
        f"  suite_b WireF1  : {c['suite_b_wire_f1_ge_minus_1pp']['real24_heads_only']:.2%} -> "
        f"{c['suite_b_wire_f1_ge_minus_1pp']['real24_joint_w20']:.2%} "
        f"({c['suite_b_wire_f1_ge_minus_1pp']['delta']:+.2%}, bar >= -1.00%) "
        f"[{'PASS' if c['suite_b_wire_f1_ge_minus_1pp']['passed'] else 'FAIL'}]",
        flush=True,
    )
    print(
        f"  BV1dV411j7MN A->W: real13_heads={bv['real13_heads_only']} | "
        f"real24_heads={bv['real24_heads_only']} -> real24_joint_w20={bv['real24_joint_w20']} "
        f"({bv['delta_joint_vs_heads']:+d})",
        flush=True,
    )


def evaluate_blind_row_detailed(
    model_name: str,
    videos: Sequence[dict[str, Any]],
    *,
    actions: Sequence[str],
    predict_probs: Callable[[dict[str, Any]], np.ndarray],
    decode_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any], list[str]], tuple[list[dict[str, Any]], np.ndarray]],
    protocol: dict[str, Any],
    allowed: list[str],
) -> dict[str, Any]:
    """Exact blind-test evaluator matching ml/eval_blind_test_electricity.py with full per-video metrics."""
    records: list[dict[str, Any]] = []
    per_video_rows: list[dict[str, Any]] = []
    per_video_by_id: dict[str, dict[str, Any]] = {}
    all_gt_labels: list[np.ndarray] = []
    all_pred_states: list[np.ndarray] = []

    idx_adj = actions.index("adjust_instrument")
    idx_wire = actions.index("wire_connect")

    for video in videos:
        vid = video["id"]
        gt_labels = np.asarray(video["labels"], dtype=np.int64)
        gt_times = np.asarray(video["times"], dtype=np.float64)
        gt_segs = tve.labels_to_segments(gt_labels, gt_times, actions)

        pred_times = served.window_times(len(video["rgb"]))
        if not len(pred_times):
            raise ValueError(f"{vid}: no serving windows")
        probs = predict_probs({**video, "times": pred_times})
        pred_segs, pred_states = decode_fn(probs, pred_times, protocol, allowed)

        rec = tve._evaluate_single_video_record(
            vid,
            "electricity",
            protocol,
            gt_labels,
            gt_times,
            gt_segs,
            pred_segs,
            pred_states,
            pred_times,
        )
        records.append(rec)

        aligned_pred = tve.align_predictions_to_times(pred_states, pred_times, gt_times)
        all_gt_labels.append(gt_labels)
        all_pred_states.append(aligned_pred)

        vid_cls = blind_eval.compute_confusion_and_class_metrics(
            gt_labels, aligned_pred, actions, ELECTRICITY_CLASSES,
        )
        a_to_w = int(((gt_labels == idx_adj) & (aligned_pred == idx_wire)).sum())
        w_to_a = int(((gt_labels == idx_wire) & (aligned_pred == idx_adj)).sum())
        vrow = {
            "video": vid,
            "window_acc": float(rec["window_acc"]),
            "window_correct": int(rec["window_correct"]),
            "window_total": int(rec["window_total"]),
            "macro_recall": float(vid_cls["macro_recall"]),
            "macro_f1": float(vid_cls["macro_f1"]),
            "f1@0.10": float(rec["f1"][0.10]["f1"]),
            "f1@0.25": float(rec["f1"][0.25]["f1"]),
            "f1@0.50": float(rec["f1"][0.50]["f1"]),
            "edit_score": float(rec["edit_score"]),
            "grounded_step": float(rec["step_metrics"]["grounded"]["agreement"]),
            "grounded_step_details": rec["step_metrics"]["grounded"],
            "adjust_instrument": vid_cls["per_action"]["adjust_instrument"],
            "wire_connect": vid_cls["per_action"]["wire_connect"],
            "adjust_to_wire": a_to_w,
            "wire_to_adjust": w_to_a,
            "per_action": vid_cls["per_action"],
            "per_action_f1": {c: float(vid_cls["per_action"][c]["f1"]) for c in ELECTRICITY_CLASSES},
            "per_action_recall": {
                c: (vid_cls["per_action"][c]["recall"] if vid_cls["per_action"][c]["support"] > 0 else None)
                for c in ELECTRICITY_CLASSES
            },
            "pred_segment_count": int(rec["pred_segment_count"]),
            "gt_segment_count": int(rec["gt_segment_count"]),
        }
        per_video_rows.append(vrow)
        per_video_by_id[vid] = vrow

    agg = tve.aggregate_video_evaluations(records, tve.DEFAULT_THRESHOLDS)
    y_cat = np.concatenate(all_gt_labels) if all_gt_labels else np.zeros(0, dtype=np.int64)
    p_cat = np.concatenate(all_pred_states) if all_pred_states else np.zeros(0, dtype=np.int64)
    cls_metrics = blind_eval.compute_confusion_and_class_metrics(y_cat, p_cat, actions, ELECTRICITY_CLASSES)

    pooled_a_to_w = int(((y_cat == idx_adj) & (p_cat == idx_wire)).sum())
    pooled_w_to_a = int(((y_cat == idx_wire) & (p_cat == idx_adj)).sum())

    overall = {
        "videos": int(agg["videos"]),
        "window_acc": float(agg["window_acc"]),
        "window_correct": int(agg["window_correct"]),
        "window_total": int(agg["window_total"]),
        "macro_recall": float(cls_metrics["macro_recall"]),
        "macro_f1": float(cls_metrics["macro_f1"]),
        "macro_recall_all6": float(cls_metrics["macro_recall_all6"]),
        "macro_f1_all6": float(cls_metrics["macro_f1_all6"]),
        "f1@0.10": float(agg["f1_micro"]["f1@0.10"]["f1"]),
        "f1@0.25": float(agg["f1_micro"]["f1@0.25"]["f1"]),
        "f1@0.50": float(agg["f1_micro"]["f1@0.50"]["f1"]),
        "f1_micro": agg["f1_micro"],
        "f1_macro": agg["f1_macro"],
        "edit_score": float(agg["edit_score"]),
        "grounded_step": float(agg["grounded_step"]["agreement"]),
        "grounded_step_details": agg["grounded_step"],
        "legacy_step_details": agg["legacy_step"],
        "total_steps": int(agg["total_steps"]),
        "adjust_instrument": cls_metrics["per_action"]["adjust_instrument"],
        "wire_connect": cls_metrics["per_action"]["wire_connect"],
        "adjust_to_wire": pooled_a_to_w,
        "wire_to_adjust": pooled_w_to_a,
        "per_action_f1": {c: float(cls_metrics["per_action"][c]["f1"]) for c in ELECTRICITY_CLASSES},
    }

    return {
        "model": model_name,
        "overall": overall,
        "per_action": cls_metrics["per_action"],
        "confusion_matrix": cls_metrics["confusion_matrix"],
        "per_video": per_video_rows,
        "per_video_by_id": per_video_by_id,
    }


def step3_blind_replay(device: torch.device) -> dict[str, Any]:
    """One-shot 4-row blind replay on ml/annotations/blind-test-20261127-electricity.json."""
    t0 = time.monotonic()
    actions = round_data.semantic.ACTIONS

    videos = blind_eval.load_blind_test_videos(ANN_BLIND, FEAT_BLIND, device)
    loaded_ids = [v["id"] for v in videos]
    print(f"\n[STEP3] loaded {len(videos)} blind-test videos: {loaded_ids}", flush=True)
    if sorted(loaded_ids) != sorted(EXPECTED_BLIND_VIDEOS):
        raise ValueError(f"Unexpected blind-test video list: {loaded_ids}")

    dino_dir = FEAT_BLIND / "dino"
    inputs = round_data.DinoInputs()
    inputs.add_many(videos, dino_dir)

    store = FrameFeatureStore(FEATURE_SET, dino_dir)
    mstcn.register_videos_with_dino_dir(store, videos, dino_dir)

    r13_heads = make_heads_predictor(REAL13_HEADS_DIR, inputs, device)
    r24_heads = make_heads_predictor(REAL24_HEADS_DIR, inputs, device)

    r13_tcn_cfg = joint_eval.load_mstcn2_config(REAL13_MSTCN2_DIR)
    r24_tcn_cfg = joint_eval.load_mstcn2_config(REAL24_MSTCN2_5SEED_DIR)
    r13_tcn = joint_eval.make_tcn_predictor(REAL13_MSTCN2_DIR, r13_tcn_cfg, store, device)
    r24_tcn = joint_eval.make_tcn_predictor(REAL24_MSTCN2_5SEED_DIR, r24_tcn_cfg, store, device)

    decode_o10 = make_viterbi_decoder(actions, VITERBI_O10)
    decode_o20 = make_viterbi_decoder(actions, VITERBI_O20)

    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})

    rows = (
        (
            "historical_real13_joint_w50_o20",
            lambda v: (1.0 - W_HIST_REAL13_JOINT) * r13_heads(v) + W_HIST_REAL13_JOINT * np.asarray(r13_tcn(v), dtype=np.float64),
            decode_o20,
        ),
        ("real13_heads_only", r13_heads, decode_o10),
        ("real24_heads_only", r24_heads, decode_o10),
        (
            "real24_joint_w20",
            lambda v: (1.0 - W_REAL24_JOINT) * r24_heads(v) + W_REAL24_JOINT * np.asarray(r24_tcn(v), dtype=np.float64),
            decode_o10,
        ),
    )

    results: dict[str, dict[str, Any]] = {}
    for name, predictor, decoder in rows:
        ts = time.monotonic()
        results[name] = evaluate_blind_row_detailed(
            name,
            videos,
            actions=actions,
            predict_probs=predictor,
            decode_fn=decoder,
            protocol=protocol,
            allowed=allowed,
        )
        print(f"[STEP3] evaluated {name} in {time.monotonic() - ts:.2f}s", flush=True)

    # Sanity check against historical blind_report.json
    hist_ov = results["historical_real13_joint_w50_o20"]["overall"]
    win_diff = abs(hist_ov["window_acc"] - HIST_WIN_ACC_TARGET)
    adj_diff = abs(hist_ov["adjust_instrument"]["f1"] - HIST_ADJ_F1_TARGET)
    sanity = {
        "target_win_acc": HIST_WIN_ACC_TARGET,
        "actual_win_acc": hist_ov["window_acc"],
        "abs_diff_win_acc": win_diff,
        "target_adj_f1": HIST_ADJ_F1_TARGET,
        "actual_adj_f1": hist_ov["adjust_instrument"]["f1"],
        "abs_diff_adj_f1": adj_diff,
        "passed": bool(win_diff < 1e-4 and adj_diff < 1e-4),
    }

    return {
        "annotations": str(ANN_BLIND.resolve()),
        "features_dir": str(FEAT_BLIND.resolve()),
        "videos": loaded_ids,
        "classes": list(ELECTRICITY_CLASSES),
        "historical_sanity_check": sanity,
        "results": results,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def print_step3_tables(blind: dict[str, Any]) -> None:
    results = blind["results"]
    order = (
        "historical_real13_joint_w50_o20",
        "real13_heads_only",
        "real24_heads_only",
        "real24_joint_w20",
    )

    sanity = blind["historical_sanity_check"]
    print(
        f"\n=== STEP 3 HISTORICAL SANITY CHECK [{'PASS' if sanity['passed'] else 'FAIL'}] ===\n"
        f"  historical_real13_joint_w50_o20: WinAcc={sanity['actual_win_acc']:.4%} (target {sanity['target_win_acc']:.4%}, diff={sanity['abs_diff_win_acc']:.2e}) | "
        f"AdjF1={sanity['actual_adj_f1']:.4%} (target {sanity['target_adj_f1']:.4%}, diff={sanity['abs_diff_adj_f1']:.2e})",
        flush=True,
    )

    print("\n=== STEP 3 BLIND REPLAY — POOLED OVERALL METRICS ===", flush=True)
    hdr1 = (
        f"{'Model':32} {'WinAcc':>7} {'MacF1':>7} {'GrdStp':>7} {'F1@.25':>7} {'F1@.50':>7} {'Edit':>7} "
        f"{'AdjP':>7} {'AdjR':>7} {'AdjF1':>7} {'WireP':>7} {'WireR':>7} {'WireF1':>7} {'A->W':>5} {'W->A':>5}"
    )
    print(hdr1, flush=True)
    print("-" * len(hdr1), flush=True)
    for name in order:
        ov = results[name]["overall"]
        adj = ov["adjust_instrument"]
        wire = ov["wire_connect"]
        print(
            f"{name:32} {ov['window_acc']:7.2%} {ov['macro_f1']:7.2%} {ov['grounded_step']:7.2%} "
            f"{ov['f1@0.25']:7.2%} {ov['f1@0.50']:7.2%} {ov['edit_score']:7.2%} "
            f"{adj['precision']:7.2%} {adj['recall']:7.2%} {adj['f1']:7.2%} "
            f"{wire['precision']:7.2%} {wire['recall']:7.2%} {wire['f1']:7.2%} "
            f"{ov['adjust_to_wire']:5d} {ov['wire_to_adjust']:5d}",
            flush=True,
        )

    print("\n=== STEP 3 BLIND REPLAY — POOLED PER-CLASS F1 (ALL 6 ACTIONS) ===", flush=True)
    hdr_cls = (
        f"{'Model':32} {'WireF1':>8} {'AdjF1':>8} {'ReadF1':>8} {'WritF1':>8} {'HandF1':>8} {'BgF1':>8}"
    )
    print(hdr_cls, flush=True)
    print("-" * len(hdr_cls), flush=True)
    for name in order:
        f1s = results[name]["overall"]["per_action_f1"]
        print(
            f"{name:32} "
            + " ".join(f"{f1s[c]:8.2%}" for c in ELECTRICITY_CLASSES),
            flush=True,
        )

    print("\n=== STEP 3 BLIND REPLAY — PER-VIDEO COMPARISON ===", flush=True)
    for vid in EXPECTED_BLIND_VIDEOS:
        print(f"\n-- {vid} --", flush=True)
        print(hdr1, flush=True)
        print("-" * len(hdr1), flush=True)
        for name in order:
            vr = results[name]["per_video_by_id"][vid]
            adj = vr["adjust_instrument"]
            wire = vr["wire_connect"]
            print(
                f"{name:32} {vr['window_acc']:7.2%} {vr['macro_f1']:7.2%} {vr['grounded_step']:7.2%} "
                f"{vr['f1@0.25']:7.2%} {vr['f1@0.50']:7.2%} {vr['edit_score']:7.2%} "
                f"{adj['precision']:7.2%} {adj['recall']:7.2%} {adj['f1']:7.2%} "
                f"{wire['precision']:7.2%} {wire['recall']:7.2%} {wire['f1']:7.2%} "
                f"{vr['adjust_to_wire']:5d} {vr['wire_to_adjust']:5d}",
                flush=True,
            )
        print(f"  Per-class F1 ({vid}):", flush=True)
        print("  " + hdr_cls, flush=True)
        for name in order:
            f1s = results[name]["per_video_by_id"][vid]["per_action_f1"]
            print("  " + f"{name:32} " + " ".join(f"{f1s[c]:8.2%}" for c in ELECTRICITY_CLASSES), flush=True)


def main() -> int:
    started = time.monotonic()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[START] device={device}", flush=True)

    # Step 1: Complete 5-seed Real24 MS-TCN++ ensemble
    step1_info = step1_train_5seed_mstcn2(device)

    # Step 2: Pre-blind dev gate & frozen recipe (written before blind replay)
    pre_blind = step2_pre_blind_dev_gate(device, step1_info)

    # Step 3: One-shot 4-row blind replay
    blind_replay = step3_blind_replay(device)
    print_step3_tables(blind_replay)

    full_report = {
        "schema_version": 1,
        "device": str(device),
        "step1_training": step1_info,
        "step2_pre_blind_dev_gate": pre_blind,
        "step3_blind_replay": blind_replay,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    diag.write_json_atomic(BLIND_REPLAY_REPORT_PATH, full_report)
    print(f"\n[DONE] saved full report to {BLIND_REPLAY_REPORT_PATH} (total={full_report['elapsed_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
