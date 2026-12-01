"""Merge Batch 4 into Real33, train 5-seed Real33+Sim400 heads & MS-TCN++, and compare Real24 vs Real33.

Reuses helpers from ml/run_real24_heads_experiment.py and ml/run_real24_mstcn2_5seed_and_blind_replay.py
for 100% parity with the Real24 training, fusion, and evaluation recipe.
Strictly excludes blind_v2 from training and evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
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
import eval_electricity_b3d100_joint as eval_joint
import predict_universal_video as served
import run_electricity_b3d100_mstcn2 as mstcn
import run_real24_heads_experiment as r24_heads
import run_real24_mstcn2_5seed_and_blind_replay as r24_tcn
import train_universal_electricity_round as round_data
from experiment_evaluation import build_protocol
from mstcn2_model import FrameFeatureStore

# Annotation & feature paths
ANN_REAL24 = ROOT / "ml/annotations/electricity-public-20261127-real24-merged.json"
ANN_BATCH4 = ROOT / "ml/annotations/electricity-public-20261127-batch4.json"
ANN_BLIND_V1 = ROOT / "ml/annotations/blind-test-20261127-electricity.json"
ANN_BLIND_V2 = ROOT / "ml/annotations/blind-v2-20261127-electricity.json"
ANN_REAL33 = ROOT / "ml/annotations/electricity-public-20261127-real33-merged.json"

FEAT_REAL24 = ROOT / "output/electricity-public-20261127-real24-merged/features"
FEAT_BATCH4 = ROOT / "output/public-20261127-electricity-batch4/features"
FEAT_REAL33 = ROOT / "output/electricity-public-20261127-real33-merged/features"
FEAT_BLIND_V1 = ROOT / "output/blind-test-20261127-electricity/features"

# Model checkpoints & outputs
REAL24_HEADS_DIR = r24_tcn.REAL24_HEADS_DIR
REAL24_MSTCN2_DIR = r24_tcn.REAL24_MSTCN2_5SEED_DIR
OUT_DIR = ROOT / "output/electricity-real33-b3d400-strat65"
REAL33_HEADS_DIR = OUT_DIR / "heads"
REAL33_MSTCN2_DIR = OUT_DIR / "mstcn2_5seed"
REPORT_PATH = OUT_DIR / "real24_vs_real33_report.json"

# Parity-locked hyperparameters (identical to Real24)
SIM_COUNT = r24_heads.SIM_COUNT  # 400
SIM_WEIGHT = r24_heads.SIM_WEIGHT  # 0.35
STRATIFIED_REAL_RATIO = r24_heads.STRATIFIED_REAL_RATIO  # 0.65
REAL_ONLY_STATS = r24_heads.REAL_ONLY_STATS  # True
HEAD_STEPS = r24_heads.HEAD_STEPS  # 9690
NUM_SEEDS = r24_tcn.NUM_SEEDS  # 5
SEEDS = r24_tcn.SEEDS  # 20261102..20261106
FEATURE_SET = r24_tcn.FEATURE_SET  # dino_hand_rgb
MSTCN2_CFG = dict(r24_tcn.MSTCN2_CFG)  # hidden=128, layers=6, stages=1, dropout=0.5
TRAIN_STEPS = r24_tcn.TRAIN_STEPS  # 1200
W_JOINT = r24_tcn.W_REAL24_JOINT  # 0.20
VITERBI_O10 = dict(r24_tcn.VITERBI_O10)  # s=2.0, o=1.0, bg=0.5, conf=0.35, min_seg=1.0

EXPECTED_BLIND_V2 = ("BV1mb421q7hE", "BV19bDGBUE89", "BV1FK421Y7V3")
MODEL_ORDER = ("real24_heads_only", "real24_joint_w20", "real33_heads_only", "real33_joint_w20")


def step1_merge_and_validate() -> dict[str, Any]:
    """Export blind_v2, merge Real24 + Batch4 train into Real33, validate isolation, and unify features."""
    r24 = json.loads(ANN_REAL24.read_text(encoding="utf-8"))
    b4 = json.loads(ANN_BATCH4.read_text(encoding="utf-8"))
    blind_v1 = json.loads(ANN_BLIND_V1.read_text(encoding="utf-8"))

    blind_v1_ids = set(blind_v1.get("videos", {}).keys()) | set(blind_v1.get("holdout", []))
    b4_blind_v2_ids = list(b4.get("splits", {}).get("blind_v2", []))
    b4_train_ids = list(b4.get("splits", {}).get("train", []))

    assert sorted(b4_blind_v2_ids) == sorted(EXPECTED_BLIND_V2), f"Unexpected blind_v2: {b4_blind_v2_ids}"
    assert len(b4_train_ids) == 9, f"Expected 9 Batch 4 train videos, got {len(b4_train_ids)}"
    assert not (set(b4_blind_v2_ids) & blind_v1_ids), "blind_v2 overlaps blind_v1!"

    blind_v2_videos = {
        bvid: r24_heads._validate_segments(bvid, b4["videos"][bvid])
        for bvid in b4_blind_v2_ids
    }
    blind_v2_ann = {
        "schema_version": 1,
        "root": b4["root"],
        "holdout": list(b4_blind_v2_ids),
        "rejected": {},
        "videos": blind_v2_videos,
        "notes": (
            "Held-out blind_v2 electricity benchmark split from electricity-public-20261127-batch4.json; "
            "strictly excluded from Real33 training and dev/blind_v1 evaluation."
        ),
    }
    round_data.write_json_atomic(ANN_BLIND_V2, blind_v2_ann)
    blind_v2_ids = set(blind_v2_videos.keys()) | set(blind_v2_ann["holdout"])

    videos: dict[str, list[list]] = {}
    train_ids: list[str] = []
    holdout_ids: list[str] = []
    dev_confirm_ids: list[str] = []

    def add_video(bvid: str, segments: list, split: str) -> None:
        if bvid in videos:
            raise ValueError(f"Duplicate BVID detected: {bvid}")
        if bvid in blind_v1_ids:
            raise ValueError(f"BVID {bvid} overlaps blind-test-20261127-electricity.json!")
        if bvid in blind_v2_ids:
            raise ValueError(f"BVID {bvid} overlaps blind-v2-20261127-electricity.json!")
        videos[bvid] = r24_heads._validate_segments(bvid, segments)
        if split == "train":
            train_ids.append(bvid)
        elif split == "holdout":
            holdout_ids.append(bvid)
        elif split == "dev_confirm":
            dev_confirm_ids.append(bvid)
        else:
            raise ValueError(f"Unknown split {split!r} for {bvid}")

    for split_name in ("train", "holdout", "dev_confirm"):
        for bvid in r24["splits"][split_name]:
            add_video(bvid, r24["videos"][bvid], split_name)
    for bvid in b4_train_ids:
        add_video(bvid, b4["videos"][bvid], "train")

    assert len(train_ids) == 33, f"Expected 33 train videos, got {len(train_ids)}"
    assert sorted(holdout_ids) == sorted(r24_heads.SUITE_B_IDS), f"Unexpected Suite B: {holdout_ids}"
    assert sorted(dev_confirm_ids) == sorted(r24_heads.DEV_CONFIRM_IDS), f"Unexpected dev_confirm: {dev_confirm_ids}"
    assert len(videos) == 37, f"Expected 37 total videos, got {len(videos)}"
    assert not (set(videos.keys()) & blind_v1_ids), "Real33 overlaps blind_v1!"
    assert not (set(videos.keys()) & blind_v2_ids), "Real33 overlaps blind_v2!"

    merged_ann = {
        "schema_version": 1,
        "root": "datasets/electricity-public-20261127-real33-merged",
        "holdout": holdout_ids + dev_confirm_ids,
        "splits": {
            "train": train_ids,
            "holdout": holdout_ids,
            "dev_confirm": dev_confirm_ids,
        },
        "rejected": r24.get("rejected", {}),
        "videos": videos,
    }
    round_data.write_json_atomic(ANN_REAL33, merged_ann)

    for bvid in videos:
        for subdir, ext in (("rgb", ".npy"), ("boxes", ".npy"), ("dino", ".npz")):
            src1 = FEAT_REAL24 / subdir / f"{bvid}{ext}"
            src2 = FEAT_BATCH4 / subdir / f"{bvid}{ext}"
            src = src1 if src1.is_file() else (src2 if src2.is_file() else None)
            if src is None:
                raise FileNotFoundError(f"Missing {subdir} feature for {bvid} in {FEAT_REAL24} or {FEAT_BATCH4}")
            dst = FEAT_REAL33 / subdir / f"{bvid}{ext}"
            r24_heads._link_or_copy(src, dst)
            if not dst.is_file() or dst.stat().st_size == 0:
                raise FileNotFoundError(f"Unified feature missing/empty: {dst}")

    print(
        f"[STEP 1] Saved blind_v2 ({len(blind_v2_videos)}) -> {ANN_BLIND_V2.name}; "
        f"merged Real33 ({len(train_ids)} train, {len(holdout_ids)} suite_b, {len(dev_confirm_ids)} dev_confirm) "
        f"-> {ANN_REAL33.name}; overlap(blind_v1, blind_v2)=0; unified features verified at {FEAT_REAL33}",
        flush=True,
    )
    return merged_ann


def _load_training_pool(device: torch.device) -> tuple[list[dict], list[dict], list[dict]]:
    """Load 74 frozen + 33 real electricity + 400 sim training videos with strict isolation checks."""
    backbone = round_data.LazyBackbone(round_data.semantic.BACKBONE, device)
    try:
        ann_train, annotated, pend_train, pendulum = round_data.load_frozen_dataset(backbone, device)
        public_train, public_non_train = round_data.load_new_electricity_dataset(
            ANN_REAL33, FEAT_REAL33, backbone, device,
        )
    finally:
        backbone.release()

    sim = round_data.load_sim_electricity_dataset(mstcn.DEFAULT_SIM_DIR, mstcn.DEFAULT_SIM_FEATURES, device)
    frozen_train, frozen_test = ann_train + pend_train, annotated + pendulum
    eval_joint.validate_isolation(frozen_train, frozen_test, public_train, public_non_train, sim)
    assert len(frozen_train) == 74, f"Expected 74 frozen train videos, got {len(frozen_train)}"
    assert len(public_train) == 33, f"Expected 33 real33 train videos, got {len(public_train)}"
    assert len(public_non_train) == 4, f"Expected 4 non-train electricity videos, got {len(public_non_train)}"
    assert len(sim) == SIM_COUNT, f"Expected {SIM_COUNT} sim videos, got {len(sim)}"
    return frozen_train, public_train, sim


def step2_train_heads(
    frozen_train: list[dict], public_train: list[dict], sim: list[dict], device: torch.device,
) -> dict[str, Any]:
    """Train or resume 5-seed Real33+Sim400 window heads."""
    train_groups = (
        (frozen_train, round_data.FROZEN_DINO_FEATURES),
        (public_train, FEAT_REAL33 / "dino"),
        (sim, mstcn.DEFAULT_SIM_FEATURES / "dino"),
    )
    manifest = eval_joint.head_manifest(
        SimpleNamespace(
            sim_weight=SIM_WEIGHT,
            stratified_real_ratio=STRATIFIED_REAL_RATIO,
            real_only_stats=REAL_ONLY_STATS,
            head_steps=HEAD_STEPS,
        ),
        train_groups,
    )
    train_inputs = round_data.DinoInputs()
    for videos, directory in train_groups:
        train_inputs.add_many(videos, directory)

    print(
        f"[STEP 2] heads device={device} pool={len(frozen_train) + len(public_train) + len(sim)} "
        f"(frozen={len(frozen_train)}, real33={len(public_train)}, sim={len(sim)}) "
        f"strat={STRATIFIED_REAL_RATIO} sim_w={SIM_WEIGHT} steps={HEAD_STEPS}",
        flush=True,
    )
    r24_heads.train_or_resume_real24_heads(
        REAL33_HEADS_DIR, manifest, frozen_train + public_train + sim,
        train_inputs, device, {v["source"] for v in sim},
    )
    return manifest


def step3_train_mstcn2(
    frozen_train: list[dict], public_train: list[dict], sim: list[dict], device: torch.device,
) -> dict[str, Any]:
    """Train or resume 5-seed Real33+Sim400 MS-TCN++ ensemble."""
    t0 = time.monotonic()
    REAL33_MSTCN2_DIR.mkdir(parents=True, exist_ok=True)
    actions = round_data.semantic.ACTIONS
    missing = [i for i in range(NUM_SEEDS) if not r24_tcn._member_files_exist(REAL33_MSTCN2_DIR, i)]
    cfg_path = REAL33_MSTCN2_DIR / "config.json"
    per_seed_seconds: dict[str, float] = {}

    if missing or not cfg_path.is_file():
        train_videos = frozen_train + public_train + sim
        sim_video_ids = sorted(v["id"] for v in sim)
        if missing:
            store = FrameFeatureStore(FEATURE_SET, round_data.FROZEN_DINO_FEATURES)
            mstcn.register_videos_with_dino_dir(store, frozen_train, round_data.FROZEN_DINO_FEATURES)
            mstcn.register_videos_with_dino_dir(store, public_train, FEAT_REAL33 / "dino")
            mstcn.register_videos_with_dino_dir(store, sim, mstcn.DEFAULT_SIM_FEATURES / "dino")
            for idx in missing:
                seed = SEEDS[idx]
                print(
                    f"[STEP 3] training member-{idx} (seed={seed}) | pool={len(train_videos)} "
                    f"feat={FEATURE_SET} strat={STRATIFIED_REAL_RATIO} sim_w={SIM_WEIGHT} steps={TRAIN_STEPS}",
                    flush=True,
                )
                ts = time.monotonic()
                model, mean, std = mstcn.fit_mstcn2_joint(
                    train_videos, len(actions), MSTCN2_CFG, device, seed,
                    feature_store=store, sim_ids=set(sim_video_ids), sim_weight=SIM_WEIGHT,
                    train_steps=TRAIN_STEPS, background_index=actions.index("background"),
                    stratified_real_ratio=STRATIFIED_REAL_RATIO, real_only_stats=REAL_ONLY_STATS,
                )
                mstcn.save_mstcn2_member(REAL33_MSTCN2_DIR, idx, model, mean, std)
                per_seed_seconds[f"member-{idx}"] = round(time.monotonic() - ts, 2)
                print(f"[STEP 3] saved member-{idx} in {per_seed_seconds[f'member-{idx}']}s", flush=True)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        diag.write_json_atomic(cfg_path, {
            "actions": actions, "arch": "mstcn2", "feature_set": FEATURE_SET,
            "base_head": "v3_dino_oof", "blend": W_JOINT, "sim_weight": SIM_WEIGHT,
            "stratified_real_ratio": STRATIFIED_REAL_RATIO, "real_only_stats": REAL_ONLY_STATS,
            "sim_videos": len(sim_video_ids), "sim_video_ids": sim_video_ids,
            "train_videos": len(train_videos), "train_steps": TRAIN_STEPS, **MSTCN2_CFG,
        })
    else:
        print(f"[STEP 3] all {NUM_SEEDS} MS-TCN++ members already present in {REAL33_MSTCN2_DIR}", flush=True)

    cfg = eval_joint.load_mstcn2_config(
        REAL33_MSTCN2_DIR, sim_weight=SIM_WEIGHT, expected_sim_count=SIM_COUNT,
        stratified_real_ratio=STRATIFIED_REAL_RATIO, real_only_stats=REAL_ONLY_STATS,
    )
    return {
        "output_dir": str(REAL33_MSTCN2_DIR.resolve()),
        "trained_members": [f"member-{i}" for i in missing],
        "seeds": list(SEEDS),
        "per_seed_seconds": per_seed_seconds,
        "train_videos": cfg["train_videos"],
        "sim_videos": cfg["sim_videos"],
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def _build_four_predictors(
    dino_inputs: round_data.DinoInputs, store: FrameFeatureStore, device: torch.device,
) -> dict[str, Any]:
    r24_h = r24_tcn.make_heads_predictor(REAL24_HEADS_DIR, dino_inputs, device)
    r33_h = r24_tcn.make_heads_predictor(REAL33_HEADS_DIR, dino_inputs, device)
    r24_t = eval_joint.make_tcn_predictor(REAL24_MSTCN2_DIR, eval_joint.load_mstcn2_config(REAL24_MSTCN2_DIR), store, device)
    r33_t = eval_joint.make_tcn_predictor(REAL33_MSTCN2_DIR, eval_joint.load_mstcn2_config(REAL33_MSTCN2_DIR), store, device)
    return {
        "real24_heads_only": r24_h,
        "real24_joint_w20": lambda v: (1.0 - W_JOINT) * r24_h(v) + W_JOINT * np.asarray(r24_t(v), dtype=np.float64),
        "real33_heads_only": r33_h,
        "real33_joint_w20": lambda v: (1.0 - W_JOINT) * r33_h(v) + W_JOINT * np.asarray(r33_t(v), dtype=np.float64),
    }


def step4_evaluate_real24_vs_real33(device: torch.device) -> dict[str, Any]:
    """Compare 4 rows (Real24 vs Real33, heads-only vs joint w=0.20) on dev_all5 and blind_v1."""
    actions = round_data.semantic.ACTIONS
    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})
    decode_o10 = r24_tcn.make_viterbi_decoder(actions, VITERBI_O10)

    # --- dev_all5 (suite_a, suite_b, dev_confirm, dev_all5) ---
    dev_splits = r24_tcn.load_real24_dev_stride1(device)
    dev_all5 = dev_splits["dev_all5"]
    dev_inputs = round_data.DinoInputs()
    dev_inputs.add_many(dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    dev_inputs.add_many(dev_splits["suite_b"] + dev_splits["dev_confirm"], FEAT_REAL24 / "dino")
    dev_store = FrameFeatureStore(FEATURE_SET, round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(dev_store, dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    mstcn.register_videos_with_dino_dir(dev_store, dev_splits["suite_b"] + dev_splits["dev_confirm"], FEAT_REAL24 / "dino")

    dev_preds = _build_four_predictors(dev_inputs, dev_store, device)
    pred_times = {v["id"]: served.window_times(len(v["rgb"])) for v in dev_all5}
    dev_metrics: dict[str, dict[str, Any]] = {}
    for name in MODEL_ORDER:
        pmap = {v["id"]: dev_preds[name]({**v, "times": pred_times[v["id"]]}) for v in dev_all5}
        dev_metrics[name] = {
            sname: ablate.evaluate_split_full(
                svids, pmap, pred_times, actions=actions, decode_fn=decode_o10, protocol=protocol, allowed=allowed,
            )[0]
            for sname, svids in dev_splits.items()
        }

    # --- blind_v1 (fixed regression benchmark; blind_v2 strictly excluded) ---
    blind_videos = blind_eval.load_blind_test_videos(ANN_BLIND_V1, FEAT_BLIND_V1, device)
    loaded_ids = [v["id"] for v in blind_videos]
    assert sorted(loaded_ids) == sorted(r24_tcn.EXPECTED_BLIND_VIDEOS), f"Unexpected blind_v1: {loaded_ids}"
    assert not (set(loaded_ids) & set(EXPECTED_BLIND_V2)), "blind_v2 leaked into blind_v1 evaluation!"

    blind_dino = FEAT_BLIND_V1 / "dino"
    blind_inputs = round_data.DinoInputs()
    blind_inputs.add_many(blind_videos, blind_dino)
    blind_store = FrameFeatureStore(FEATURE_SET, blind_dino)
    mstcn.register_videos_with_dino_dir(blind_store, blind_videos, blind_dino)
    blind_preds = _build_four_predictors(blind_inputs, blind_store, device)

    blind_results = {
        name: r24_tcn.evaluate_blind_row_detailed(
            name, blind_videos, actions=actions, predict_probs=blind_preds[name],
            decode_fn=decode_o10, protocol=protocol, allowed=allowed,
        )
        for name in MODEL_ORDER
    }

    return {
        "dev_all5": {
            "splits": {k: [v["id"] for v in vs] for k, vs in dev_splits.items()},
            "metrics": dev_metrics,
        },
        "blind_v1": {
            "annotations": str(ANN_BLIND_V1.resolve()),
            "videos": loaded_ids,
            "classes": list(r24_tcn.ELECTRICITY_CLASSES),
            "results": blind_results,
        },
    }


def _print_comparison_tables(eval_data: dict[str, Any]) -> None:
    dev_hdr = (
        f"{'Model':22} {'WinAcc':>7} {'MacF1':>7} {'F1@.25':>7} {'F1@.50':>7} "
        f"{'Edit':>7} {'AdjF1':>7} {'WireF1':>7} {'A->W':>5} {'W->A':>5}"
    )
    dev_m = eval_data["dev_all5"]["metrics"]
    for split in ("suite_a", "suite_b", "dev_confirm", "dev_all5"):
        print(f"\n=== DEV :: {split.upper()} (42/29/29 T=0.9, delta=0.0, Viterbi s=2.0 o=1.0) ===", flush=True)
        print(dev_hdr, flush=True)
        print("-" * len(dev_hdr), flush=True)
        for name in MODEL_ORDER:
            print(r24_tcn._fmt_dev_row(name, dev_m[name][split]), flush=True)

    print("\n=== BLIND_V1 — POOLED OVERALL METRICS ===", flush=True)
    hdr1 = (
        f"{'Model':22} {'WinAcc':>7} {'MacF1':>7} {'GrdStp':>7} {'F1@.25':>7} {'F1@.50':>7} {'Edit':>7} "
        f"{'AdjP':>7} {'AdjR':>7} {'AdjF1':>7} {'WireP':>7} {'WireR':>7} {'WireF1':>7} {'A->W':>5} {'W->A':>5}"
    )
    hdr_cls = f"{'Model':22} {'WireF1':>8} {'AdjF1':>8} {'ReadF1':>8} {'WritF1':>8} {'HandF1':>8} {'BgF1':>8}"
    bres = eval_data["blind_v1"]["results"]
    classes = r24_tcn.ELECTRICITY_CLASSES

    def _fmt_blind(name: str, row: dict[str, Any]) -> str:
        adj, wire = row["adjust_instrument"], row["wire_connect"]
        return (
            f"{name:22} {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} "
            f"{row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit_score']:7.2%} "
            f"{adj['precision']:7.2%} {adj['recall']:7.2%} {adj['f1']:7.2%} "
            f"{wire['precision']:7.2%} {wire['recall']:7.2%} {wire['f1']:7.2%} "
            f"{row['adjust_to_wire']:5d} {row['wire_to_adjust']:5d}"
        )

    print(hdr1, flush=True)
    print("-" * len(hdr1), flush=True)
    for name in MODEL_ORDER:
        print(_fmt_blind(name, bres[name]["overall"]), flush=True)

    print("\n=== BLIND_V1 — POOLED ALL-6-CLASS F1 ===", flush=True)
    print(hdr_cls, flush=True)
    print("-" * len(hdr_cls), flush=True)
    for name in MODEL_ORDER:
        f1s = bres[name]["overall"]["per_action_f1"]
        print(f"{name:22} " + " ".join(f"{f1s[c]:8.2%}" for c in classes), flush=True)

    print("\n=== BLIND_V1 — PER-VIDEO COMPARISON ===", flush=True)
    for vid in r24_tcn.EXPECTED_BLIND_VIDEOS:
        print(f"\n-- {vid} --", flush=True)
        print(hdr1, flush=True)
        print("-" * len(hdr1), flush=True)
        for name in MODEL_ORDER:
            print(_fmt_blind(name, bres[name]["per_video_by_id"][vid]), flush=True)
        print("  " + hdr_cls, flush=True)
        for name in MODEL_ORDER:
            f1s = bres[name]["per_video_by_id"][vid]["per_action_f1"]
            print("  " + f"{name:22} " + " ".join(f"{f1s[c]:8.2%}" for c in classes), flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real33+Sim400 heads + MS-TCN++ training and Real24 vs Real33 evaluation.")
    p.add_argument("--skip-heads", action="store_true", help="Skip Step 2 (window heads training).")
    p.add_argument("--skip-tcn", action="store_true", help="Skip Step 3 (MS-TCN++ training).")
    p.add_argument("--eval-only", action="store_true", help="Skip training steps and run Step 4 evaluation only.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    skip_heads = args.skip_heads or args.eval_only
    skip_tcn = args.skip_tcn or args.eval_only

    started = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.eval_only or not ANN_REAL33.is_file():
        step1_merge_and_validate()

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[START] device={device} skip_heads={skip_heads} skip_tcn={skip_tcn}", flush=True)

    heads_manifest: dict[str, Any] | None = None
    tcn_info: dict[str, Any] | None = None
    if not (skip_heads and skip_tcn):
        frozen_train, public_train, sim = _load_training_pool(device)
        if not skip_heads:
            heads_manifest = step2_train_heads(frozen_train, public_train, sim, device)
        if not skip_tcn:
            tcn_info = step3_train_mstcn2(frozen_train, public_train, sim, device)

    eval_data = step4_evaluate_real24_vs_real33(device)
    _print_comparison_tables(eval_data)

    report = {
        "schema_version": 1,
        "device": str(device),
        "fusion": {"rgb": 0.42, "dino": 0.29, "dinohand": 0.29, "temperature": r24_tcn.HEAD_TEMPERATURE, "delta": 0.0, "w_joint": W_JOINT},
        "viterbi": VITERBI_O10,
        "blind_v2_excluded": list(EXPECTED_BLIND_V2),
        "heads_manifest": heads_manifest,
        "mstcn2_training": tcn_info,
        **eval_data,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    round_data.write_json_atomic(REPORT_PATH, report)
    print(f"\n[DONE] saved report to {REPORT_PATH} (total={report['elapsed_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
