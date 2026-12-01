"""Train single-seed (seed=20261102) Real24+Sim400 MS-TCN++ (dino_hand_rgb) and evaluate on dev_all5.

Exact training parity with output/electricity-real13-b3d400-mstcn2-strat65/model-mstcn2-w035
(except Real13 -> Real24): 74 frozen + 24 real electricity + 400 Blender sim, dino_hand_rgb,
dropout=0.5, weight_decay=0.01, label_smoothing=0.1, 65/35 stratified sampling, sim_weight=0.35,
real_only_stats=True, 1200 steps. Strictly excludes blind-test-20261127-electricity.json.
"""

from __future__ import annotations

import json
import sys
import time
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

ANN_REAL24 = ROOT / "ml/annotations/electricity-public-20261127-real24-merged.json"
ANN_BLIND = ROOT / "ml/annotations/blind-test-20261127-electricity.json"
FEAT_REAL24 = ROOT / "output/electricity-public-20261127-real24-merged/features"
HEADS_DIR = ROOT / "output/electricity-real24-b3d400-heads-strat65/heads"
OUT_DIR = ROOT / "output/electricity-real24-b3d400-heads-strat65/mstcn2_s0"
REPORT_PATH = OUT_DIR / "report.json"

SEED_INDEX = 0
SEED = mstcn.SEED + SEED_INDEX
FEATURE_SET = "dino_hand_rgb"
MSTCN2_CFG = dict(mstcn.DEFAULT_MSTCN2_CONFIG)  # hidden=128, layers=6, stages=1, dropout=0.5
SIM_WEIGHT = 0.35
STRATIFIED_REAL_RATIO = 0.65
TRAIN_STEPS = mstcn.TRAIN_STEPS
HEAD_WEIGHTS = (0.42, 0.29, 0.29)
HEAD_TEMPERATURE = ablate.HEAD_TEMPERATURE
W_MSTCN2_LIST = (0.0, 0.20)
DELTA_ADJUST_LIST = (0.0, 0.30, 0.45)


def apply_delta_adjust(probs: np.ndarray, adjust_idx: int, delta: float) -> np.ndarray:
    if delta == 0.0:
        return probs
    logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0))
    logits[:, adjust_idx] -= float(delta)
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def load_real24_stride1(device: torch.device) -> tuple[list[dict], dict[str, list[dict]]]:
    ann = json.loads(ANN_REAL24.read_text(encoding="utf-8"))
    blind = json.loads(ANN_BLIND.read_text(encoding="utf-8"))
    blind_ids = set(blind.get("videos", {}).keys()) | set(blind.get("holdout", []))
    overlap = set(ann["videos"].keys()) & blind_ids
    if overlap:
        raise ValueError(f"Blind-test overlap detected: {sorted(overlap)}")

    suite_a = [diag.load_suite_a_video(ablate.DEFAULT_SUITE_A_ANNOTATIONS, device)]
    train24, suite_b, dev_confirm = [], [], []
    split_targets = (("train", "train24", train24), ("holdout", "suite_b", suite_b), ("dev_confirm", "dev_confirm", dev_confirm))
    with round_data.strict_rgb_cache(FEAT_REAL24 / "rgb"):
        for src_split, label_split, bucket in split_targets:
            for bvid in ann["splits"][src_split]:
                segs = ann["videos"][bvid]
                frames_dir = ROOT / ann["root"] / bvid / "frames_5fps"
                v = round_data.semantic.segment_video(bvid, bvid, frames_dir, segs, None, device, stride=1)
                v["experiment"] = "electricity"
                v["raw_segments"] = [(float(s), float(e), str(lbl)) for s, e, lbl in segs]
                v["split"] = label_split
                bucket.append(v)
    return train24, {
        "suite_a": suite_a,
        "suite_b": suite_b,
        "dev_confirm": dev_confirm,
        "dev_all5": suite_a + suite_b + dev_confirm,
    }


def predict_tcn_member(member: tuple, video: dict[str, Any], store: FrameFeatureStore, device: torch.device) -> np.ndarray:
    rgb = video["rgb"]
    frame_probs = seg.segment_probabilities([member], rgb, device, feature_store=store)
    return np.asarray(frame_probs[seg.window_frames(video["times"], len(rgb))], dtype=np.float64)


def check_promotion_bar(heads_m: dict[str, Any], cand_m: dict[str, Any]) -> dict[str, Any]:
    d_f150 = cand_m["dev_all5"]["f1@0.50"] - heads_m["dev_all5"]["f1@0.50"]
    d_adj = cand_m["suite_b"]["adjust_instrument"]["f1"] - heads_m["suite_b"]["adjust_instrument"]["f1"]
    d_wire = cand_m["suite_b"]["wire_connect"]["f1"] - heads_m["suite_b"]["wire_connect"]["f1"]
    checks = {
        "dev_all5_f1_50_ge_plus_2pp": {"delta": d_f150, "passed": d_f150 >= 0.02},
        "suite_b_adj_f1_ge_minus_1pp": {"delta": d_adj, "passed": d_adj >= -0.01},
        "suite_b_wire_f1_ge_minus_1pp": {"delta": d_wire, "passed": d_wire >= -0.01},
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def _fmt_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"{label:28} {m['window_acc']:7.2%} {m['macro_f1']:7.2%} {m['f1@0.25']:7.2%} {m['f1@0.50']:7.2%} "
        f"{m['adjust_instrument']['f1']:7.2%} {m['wire_connect']['f1']:7.2%} "
        f"{m['adjust_to_wire']:5d} {m['wire_to_adjust']:5d}"
    )


def print_tables(report: dict[str, Any]) -> None:
    hdr = f"{'Variant':28} {'WinAcc':>7} {'MacF1':>7} {'F1@.25':>7} {'F1@.50':>7} {'AdjF1':>7} {'WireF1':>7} {'A->W':>5} {'W->A':>5}"
    grid = report["grid"]
    keys = [f"w{w:.2f}_d{d:.2f}" for d in DELTA_ADJUST_LIST for w in W_MSTCN2_LIST]
    for split in ("dev_all5", "suite_b", "dev_confirm"):
        print(f"\n=== {split.upper()} (Real24 5-seed heads 42/29/29 T=0.9, Viterbi s=2.0 o=1.0 bg=0.5) ===")
        print(hdr)
        for k in keys:
            print(_fmt_row(k, grid[k][split]))

    print("\n=== PER-VIDEO (dev_all5, delta_adjust=0.00 and best delta) ===")
    for vid in report["splits"]["dev_all5"]:
        print(f"\n-- {vid} --")
        print(hdr)
        for k in keys:
            print(_fmt_row(k, grid[k]["dev_all5"]["per_video"][vid]))

    tr, dv = report["tcn_only_overfit_check"]["train24"], report["tcn_only_overfit_check"]["dev_all5"]
    tw, dw = tr["window_acc"], dv["window_acc"]
    ta, da = tr["adjust_instrument"]["f1"], dv["adjust_instrument"]["f1"]
    print("\n=== MS-TCN++ s0 ONLY (w=1.0) OVERFITTING CHECK: train24 vs dev_all5 ===")
    print(f"{'Model':20} {'TrainWinAcc':>11} {'DevWinAcc':>10} {'Gap':>8} {'TrainAdjF1':>11} {'DevAdjF1':>10} {'Gap':>8}")
    print(f"{'real24_mstcn2_s0':20} {tw:11.2%} {dw:10.2%} {tw - dw:+8.2%} {ta:11.2%} {da:10.2%} {ta - da:+8.2%}")

    print("\n=== CODEX TCN PROMOTION BAR (w=0.20 vs heads_only at same delta_adjust) ===")
    for d in DELTA_ADJUST_LIST:
        bar = report["promotion_bar"][f"delta_{d:.2f}"]
        c = bar["checks"]
        verdict = "PASS" if bar["passed"] else "FAIL"
        print(
            f"  delta={d:.2f} [{verdict}] "
            f"dev_all5 F1@0.50: {c['dev_all5_f1_50_ge_plus_2pp']['delta']:+6.2%} (>=+2.0pp) | "
            f"suite_b AdjF1: {c['suite_b_adj_f1_ge_minus_1pp']['delta']:+6.2%} (>=-1.0pp) | "
            f"suite_b WireF1: {c['suite_b_wire_f1_ge_minus_1pp']['delta']:+6.2%} (>=-1.0pp)"
        )


def main() -> int:
    started = time.monotonic()
    diag.assert_not_blind_test(ANN_REAL24, FEAT_REAL24, HEADS_DIR, OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actions = round_data.semantic.ACTIONS
    adjust_idx = actions.index("adjust_instrument")

    # 1. Load training pool: 74 frozen + 24 real electricity + 400 Blender sim
    backbone = round_data.LazyBackbone(round_data.semantic.BACKBONE, device)
    try:
        ann_train, annotated, pend_train, pendulum = round_data.load_frozen_dataset(backbone, device)
        public_train, public_non_train = round_data.load_new_electricity_dataset(ANN_REAL24, FEAT_REAL24, backbone, device)
    finally:
        backbone.release()
    sim = round_data.load_sim_electricity_dataset(mstcn.DEFAULT_SIM_DIR, mstcn.DEFAULT_SIM_FEATURES, device)
    frozen_train, frozen_test = ann_train + pend_train, annotated + pendulum
    joint_eval.validate_isolation(frozen_train, frozen_test, public_train, public_non_train, sim)
    assert len(frozen_train) == 74 and len(public_train) == 24 and len(sim) == 400

    train_videos = frozen_train + public_train + sim
    sim_ids = {v["id"] for v in sim}
    train_store = FrameFeatureStore(FEATURE_SET, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(train_store, frozen_train, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(train_store, public_train, FEAT_REAL24 / "dino")
    mstcn.register_videos_with_dino_dir(train_store, sim, mstcn.DEFAULT_SIM_FEATURES / "dino")

    print(
        f"[TRAIN] device={device} seed={SEED} pool={len(train_videos)} (frozen=74, real24=24, sim=400) "
        f"feat={FEATURE_SET} strat={STRATIFIED_REAL_RATIO} sim_w={SIM_WEIGHT} steps={TRAIN_STEPS}",
        flush=True,
    )
    t_train = time.monotonic()
    model, mean, std = mstcn.fit_mstcn2_joint(
        train_videos, len(actions), MSTCN2_CFG, device, SEED,
        feature_store=train_store, sim_ids=sim_ids, sim_weight=SIM_WEIGHT,
        train_steps=TRAIN_STEPS, background_index=actions.index("background"),
        stratified_real_ratio=STRATIFIED_REAL_RATIO, real_only_stats=True,
    )
    train_elapsed = round(time.monotonic() - t_train, 2)
    mstcn.save_mstcn2_member(OUT_DIR, SEED_INDEX, model, mean, std)
    diag.write_json_atomic(OUT_DIR / "config.json", {
        "actions": actions, "arch": "mstcn2", "feature_set": FEATURE_SET,
        "sim_weight": SIM_WEIGHT, "stratified_real_ratio": STRATIFIED_REAL_RATIO,
        "real_only_stats": True, "weight_decay": 0.01, "label_smoothing": 0.1,
        "seed": SEED, "train_videos": len(train_videos), "sim_videos": len(sim_ids),
        "train_steps": TRAIN_STEPS, **MSTCN2_CFG,
    })
    print(f"[TRAIN] saved member-0 to {OUT_DIR} in {train_elapsed}s", flush=True)
    tcn_member = (model, mean, std)

    # 2. Load eval videos (stride=1) and Real24 5-seed window heads
    train24_s1, dev_splits = load_real24_stride1(device)
    dev_all5 = dev_splits["dev_all5"]
    eval_store = FrameFeatureStore(FEATURE_SET, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(eval_store, dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(eval_store, train24_s1 + dev_splits["suite_b"] + dev_splits["dev_confirm"], FEAT_REAL24 / "dino")

    eval_inputs = round_data.DinoInputs()
    eval_inputs.add_many(dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    eval_inputs.add_many(dev_splits["suite_b"] + dev_splits["dev_confirm"], FEAT_REAL24 / "dino")

    joint_eval.check_head_files(HEADS_DIR)
    rgb_m, _ = round_data.load_members(HEADS_DIR / "universal-v3", device)
    dino_m = round_data.load_arm(HEADS_DIR / "dino-candidate", "dino", device)
    dh_m = round_data.load_arm(HEADS_DIR / "dino-candidate", "dinohand", device)

    pred_times: dict[str, np.ndarray] = {}
    p_heads: dict[str, np.ndarray] = {}
    p_tcn: dict[str, np.ndarray] = {}
    w_rgb, w_dino, w_dh = HEAD_WEIGHTS
    for v in dev_all5:
        vid = v["id"]
        pt = served.window_times(len(v["rgb"]))
        pred_times[vid] = pt
        vg = {**v, "times": pt}
        pr = np.asarray(seg.window_head_probabilities(rgb_m, vg, device), dtype=np.float64)
        pd = np.asarray(hand.probabilities(dino_m, eval_inputs(vg, "dino"), device), dtype=np.float64)
        ph = np.asarray(hand.probabilities(dh_m, eval_inputs(vg, "dinohand"), device), dtype=np.float64)
        p_heads[vid] = sharpen(w_rgb * pr + w_dino * pd + w_dh * ph, HEAD_TEMPERATURE)
        p_tcn[vid] = predict_tcn_member(tcn_member, vg, eval_store, device)
    for v in train24_s1:
        vid = v["id"]
        pt = served.window_times(len(v["rgb"]))
        pred_times[vid] = pt
        p_tcn[vid] = predict_tcn_member(tcn_member, {**v, "times": pt}, eval_store, device)

    # 3. Viterbi evaluate grid + TCN-only overfitting check
    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})
    decode = lambda probs, times, proto, _allow: tve.viterbi_protocol_decode(
        probs, times, actions, proto, return_states=True, **ablate.VITERBI_PARAMS,
    )

    grid: dict[str, Any] = {}
    for delta in DELTA_ADJUST_LIST:
        for w in W_MSTCN2_LIST:
            key = f"w{w:.2f}_d{delta:.2f}"
            probs_map = {
                v["id"]: apply_delta_adjust((1.0 - w) * p_heads[v["id"]] + w * p_tcn[v["id"]], adjust_idx, delta)
                for v in dev_all5
            }
            grid[key] = {
                sname: ablate.evaluate_split_full(
                    svids, probs_map, pred_times, actions=actions, decode_fn=decode, protocol=protocol, allowed=allowed,
                )[0]
                for sname, svids in (("dev_all5", dev_all5), ("suite_b", dev_splits["suite_b"]), ("dev_confirm", dev_splits["dev_confirm"]))
            }

    tcn_overfit = {
        "train24": ablate.evaluate_split_full(train24_s1, p_tcn, pred_times, actions=actions, decode_fn=decode, protocol=protocol, allowed=allowed)[0],
        "dev_all5": ablate.evaluate_split_full(dev_all5, p_tcn, pred_times, actions=actions, decode_fn=decode, protocol=protocol, allowed=allowed)[0],
    }
    promotion_bar = {
        f"delta_{d:.2f}": check_promotion_bar(grid[f"w0.00_d{d:.2f}"], grid[f"w0.20_d{d:.2f}"])
        for d in DELTA_ADJUST_LIST
    }
    report = {
        "schema_version": 1,
        "config": {
            "seed": SEED, "feature_set": FEATURE_SET, "mstcn2_config": MSTCN2_CFG,
            "sim_weight": SIM_WEIGHT, "stratified_real_ratio": STRATIFIED_REAL_RATIO,
            "real_only_stats": True, "weight_decay": 0.01, "label_smoothing": 0.1,
            "train_steps": TRAIN_STEPS, "head_weights": HEAD_WEIGHTS,
            "head_temperature": HEAD_TEMPERATURE, "w_mstcn2_list": W_MSTCN2_LIST,
            "delta_adjust_list": DELTA_ADJUST_LIST, "viterbi_params": ablate.VITERBI_PARAMS,
        },
        "training": {"train_videos": len(train_videos), "frozen": 74, "real24": 24, "sim": 400, "elapsed_seconds": train_elapsed},
        "splits": {k: [v["id"] for v in vs] for k, vs in dev_splits.items()} | {"train24": [v["id"] for v in train24_s1]},
        "grid": grid,
        "tcn_only_overfit_check": tcn_overfit,
        "promotion_bar": promotion_bar,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    diag.write_json_atomic(REPORT_PATH, report)
    print_tables(report)
    print(f"\n[REPORT] {REPORT_PATH} (total={report['elapsed_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
