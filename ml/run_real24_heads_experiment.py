"""Merge Batch 3 into Real24, train 5-seed Real24+Sim400 window heads, and compare Real13 vs Real24 on 5 dev videos."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "ml") not in sys.path:
    sys.path.insert(0, str(ROOT / "ml"))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

import ablate_heads_tcn_2x2 as ablate
import diagnose_adjust_vs_wire as diag
import eval_electricity_b3d100_joint as eval_joint
import predict_universal_video as served
import run_electricity_b3d100_mstcn2 as mstcn
import temporal_viterbi_eval as tve
import train_dinov2_context_model as dino_mod
import train_universal_electricity_round as round_data
from experiment_evaluation import build_protocol

semantic = round_data.semantic
seg = round_data.seg
tua = round_data.tua

ANN_REAL13 = ROOT / "ml/annotations/electricity-public-20261126-merged.json"
ANN_B3_P1 = ROOT / "ml/annotations/_batch3_part1.json"
ANN_B3_P2 = ROOT / "ml/annotations/_batch3_part2.json"
ANN_BLIND = ROOT / "ml/annotations/blind-test-20261127-electricity.json"
ANN_REAL24 = ROOT / "ml/annotations/electricity-public-20261127-real24-merged.json"

FEAT_REAL13 = ROOT / "output/electricity-public-20261126-merged/features"
FEAT_B3 = ROOT / "output/public-20261127-electricity-batch3/features"
FEAT_REAL24 = ROOT / "output/electricity-public-20261127-real24-merged/features"

REAL13_HEADS_DIR = ROOT / "output/electricity-real13-b3d400-joint-strat65/heads"
OUT_DIR = ROOT / "output/electricity-real24-b3d400-heads-strat65"
REAL24_HEADS_DIR = OUT_DIR / "heads"
REPORT_PATH = OUT_DIR / "real13_vs_real24_report.json"

SIM_COUNT = 400
SIM_WEIGHT = 0.35
STRATIFIED_REAL_RATIO = 0.65
REAL_ONLY_STATS = True
HEAD_STEPS = 9690
SEEDS = 5
SUITE_B_IDS = ("BV1dV411j7MN", "BV1zL4y1j7oa")
DEV_CONFIRM_IDS = ("BV1XYXfBJEHX", "BV1D8411j7Q8")


def _validate_segments(bvid: str, segments: list) -> list[list]:
    valid_actions = set(semantic.ACTIONS)
    if not segments:
        raise ValueError(f"{bvid}: empty segments list")
    cleaned: list[list] = []
    prev_end = -1e9
    for idx, item in enumerate(segments):
        start, end, label = float(item[0]), float(item[1]), str(item[2])
        if not (math.isfinite(start) and math.isfinite(end)) or start < 0.0 or end <= start:
            raise ValueError(f"{bvid} seg {idx}: invalid interval [{start}, {end}]")
        if start < prev_end - 1e-6:
            raise ValueError(f"{bvid} seg {idx}: unsorted or overlapping ({start} < {prev_end})")
        if label not in valid_actions:
            raise ValueError(f"{bvid} seg {idx}: invalid action label {label!r}")
        cleaned.append([start, end, label])
        prev_end = end
    return cleaned


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def merge_and_verify_dataset() -> dict[str, Any]:
    r13 = json.loads(ANN_REAL13.read_text(encoding="utf-8"))
    b3p1 = json.loads(ANN_B3_P1.read_text(encoding="utf-8"))
    b3p2 = json.loads(ANN_B3_P2.read_text(encoding="utf-8"))
    blind = json.loads(ANN_BLIND.read_text(encoding="utf-8"))

    blind_ids = set(blind.get("videos", {}).keys()) | set(blind.get("holdout", []))
    videos: dict[str, list[list]] = {}
    train_ids: list[str] = []
    holdout_ids: list[str] = []
    dev_confirm_ids: list[str] = []

    def add_video(bvid: str, segments: list, split: str) -> None:
        if bvid in videos:
            raise ValueError(f"Duplicate BVID detected: {bvid}")
        if bvid in blind_ids:
            raise ValueError(f"BVID {bvid} overlaps blind-test-20261127-electricity.json!")
        videos[bvid] = _validate_segments(bvid, segments)
        if split == "train":
            train_ids.append(bvid)
        elif split == "holdout":
            holdout_ids.append(bvid)
        elif split == "dev_confirm":
            dev_confirm_ids.append(bvid)
        else:
            raise ValueError(f"Unknown split {split!r} for {bvid}")

    r13_holdout = set(r13.get("holdout", []))
    for bvid, segs in r13["videos"].items():
        add_video(bvid, segs, "holdout" if bvid in r13_holdout else "train")

    for entry in b3p1["videos"]:
        add_video(entry["bvid"], entry["segments"], entry.get("split", "train"))

    p2_dev = set(b3p2.get("splits", {}).get("dev_confirm", b3p2.get("holdout", [])))
    for bvid, segs in b3p2["videos"].items():
        add_video(bvid, segs, "dev_confirm" if bvid in p2_dev else "train")

    assert len(train_ids) == 24, f"Expected 24 train videos, got {len(train_ids)}"
    assert sorted(holdout_ids) == sorted(SUITE_B_IDS), f"Unexpected Suite B holdout: {holdout_ids}"
    assert sorted(dev_confirm_ids) == sorted(DEV_CONFIRM_IDS), f"Unexpected dev_confirm: {dev_confirm_ids}"
    assert len(videos) == 28, f"Expected 28 total videos, got {len(videos)}"
    assert not (set(videos.keys()) & blind_ids), "Blind-test BVID overlap!"

    merged_ann = {
        "schema_version": 1,
        "root": "datasets/electricity-public-20261127-real24-merged",
        "holdout": holdout_ids + dev_confirm_ids,
        "splits": {
            "train": train_ids,
            "holdout": holdout_ids,
            "dev_confirm": dev_confirm_ids,
        },
        "rejected": r13.get("rejected", {}),
        "videos": videos,
    }
    round_data.write_json_atomic(ANN_REAL24, merged_ann)

    for bvid in videos:
        for subdir, ext in (("rgb", ".npy"), ("boxes", ".npy"), ("dino", ".npz")):
            src1 = FEAT_REAL13 / subdir / f"{bvid}{ext}"
            src2 = FEAT_B3 / subdir / f"{bvid}{ext}"
            src = src1 if src1.is_file() else (src2 if src2.is_file() else None)
            if src is None:
                raise FileNotFoundError(f"Missing {subdir} feature for {bvid} in {FEAT_REAL13} or {FEAT_B3}")
            _link_or_copy(src, FEAT_REAL24 / subdir / f"{bvid}{ext}")

    for bvid in videos:
        for subdir, ext in (("rgb", ".npy"), ("boxes", ".npy"), ("dino", ".npz")):
            p = FEAT_REAL24 / subdir / f"{bvid}{ext}"
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f"Unified feature missing/empty: {p}")

    print(
        f"[STEP 1] Merged {len(videos)} videos (train={len(train_ids)}, suite_b={len(holdout_ids)}, "
        f"dev_confirm={len(dev_confirm_ids)}); blind overlap=0; unified features verified at {FEAT_REAL24}",
        flush=True,
    )
    return merged_ann


def _atomic_save_member(weights_path: Path, norm_path: Path, model: torch.nn.Module, mean: np.ndarray, std: np.ndarray) -> None:
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_w = weights_path.with_suffix(".safetensors.tmp")
    tmp_n = norm_path.with_name(norm_path.name + ".tmp.npz")
    save_file({k: v.cpu() for k, v in model.state_dict().items()}, str(tmp_w))
    np.savez_compressed(tmp_n, mean=mean, std=std)
    tmp_w.replace(weights_path)
    tmp_n.replace(norm_path)


def train_or_resume_real24_heads(
    heads_dir: Path,
    manifest: dict[str, Any],
    train: list[dict],
    inputs: round_data.DinoInputs,
    device: torch.device,
    sim_sources: set[str],
) -> dict[str, list]:
    marker = heads_dir / "training_manifest.json"
    if marker.is_file():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError(f"{heads_dir}: training_manifest.json mismatch!")
        eval_joint.check_head_files(heads_dir)
        print(f"[STEP 2] Resumed complete heads from {heads_dir}", flush=True)
        return _load_heads(heads_dir, device)

    rgb_dir = heads_dir / "universal-v3"
    dino_dir = heads_dir / "dino-candidate"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    y = np.concatenate([v["labels"] for v in train]).astype(np.int64, copy=False)
    sources = np.concatenate([np.full(len(v["labels"]), v["source"]) for v in train])
    classes = {semantic.NAME: len(semantic.ACTIONS)}
    stats_exclude = set(sim_sources) if (REAL_ONLY_STATS and sim_sources) else None

    arm_specs = (
        ("rgb", rgb_dir, "member"),
        ("dino", dino_dir, "dino-member"),
        ("dinohand", dino_dir, "dinohand-member"),
    )
    with round_data.fast_balanced_weights(
        sim_sources=sim_sources,
        sim_weight=SIM_WEIGHT,
        stratified_real_ratio=STRATIFIED_REAL_RATIO,
    ):
        for arm, target_dir, prefix in arm_specs:
            missing = [
                idx for idx in range(SEEDS)
                if not (
                    (target_dir / f"{prefix}-{idx}.safetensors").is_file()
                    and (target_dir / f"{prefix}-{idx}-normalization.npz").is_file()
                )
            ]
            if not missing:
                print(f"[STEP 2] arm={arm} already complete ({SEEDS}/{SEEDS} seeds)", flush=True)
                continue
            t0 = time.monotonic()
            x = np.concatenate([inputs(v, arm) for v in train])
            groups = {semantic.NAME: {"x": x, "y": y, "sources": sources}}
            for idx in missing:
                s0 = time.monotonic()
                model, mean, std = tua.fit(
                    groups, classes, device, seg.SEED + idx,
                    stats_exclude_sources=stats_exclude, fixed_steps=HEAD_STEPS,
                )
                _atomic_save_member(
                    target_dir / f"{prefix}-{idx}.safetensors",
                    target_dir / f"{prefix}-{idx}-normalization.npz",
                    model, mean, std,
                )
                print(f"[STEP 2] arm={arm} seed={idx} ({seg.SEED + idx}) saved in {time.monotonic() - s0:.1f}s", flush=True)
            print(f"[STEP 2] arm={arm} done (windows={len(y)}, dim={x.shape[1]}, elapsed={time.monotonic() - t0:.1f}s)", flush=True)

    (rgb_dir / "config.json").write_text(
        json.dumps({"actions": semantic.ACTIONS, **tua.CONFIG}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (dino_dir / "config.json").write_text(
        json.dumps({
            "actions": semantic.ACTIONS, "arms": ["dino", "dinohand"],
            "temperature": round_data.BLEND_TEMPERATURE, "members": SEEDS,
            "backbone": "facebook/dinov2-base CLS tokens, ImageNet normalization, 224 input",
            "global_views": "image_views pad and center, 1536 per frame, centered by video mean",
            "hand_view": "crop_square around fill_boxes hand box, 768 per frame, frames without box count as the video mean",
            "windows": "semantic.window_inputs for dino, train_hand_context_model.hand_inputs for dinohand; 5 FPS, 6 context frames, step 3",
        }, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    eval_joint.check_head_files(heads_dir)
    round_data.write_json_atomic(marker, manifest)
    print(f"[STEP 2] Verified and finalized {heads_dir}", flush=True)
    return _load_heads(heads_dir, device)


def _load_heads(heads_dir: Path, device: torch.device) -> dict[str, list]:
    eval_joint.check_head_files(heads_dir)
    rgb, _ = round_data.load_members(heads_dir / "universal-v3", device)
    dino = {arm: round_data.load_arm(heads_dir / "dino-candidate", arm, device) for arm in ("dino", "dinohand")}
    return {"rgb": rgb, **dino}


def _load_dev_videos_stride1(merged_ann: dict[str, Any], device: torch.device) -> dict[str, list[dict]]:
    suite_a = [diag.load_suite_a_video(ablate.DEFAULT_SUITE_A_ANNOTATIONS, device)]
    suite_b, dev_confirm = [], []
    with round_data.strict_rgb_cache(FEAT_REAL24 / "rgb"):
        for split_name, target in (("holdout", suite_b), ("dev_confirm", dev_confirm)):
            for bvid in merged_ann["splits"][split_name]:
                segs = merged_ann["videos"][bvid]
                frames_dir = ROOT / merged_ann["root"] / bvid / "frames_5fps"
                v = semantic.segment_video(bvid, bvid, frames_dir, segs, None, device, stride=1)
                v["experiment"] = "electricity"
                v["raw_segments"] = [(float(s), float(e), str(lbl)) for s, e, lbl in segs]
                v["split"] = "suite_b" if split_name == "holdout" else "dev_confirm"
                target.append(v)
    return {
        "suite_a": suite_a,
        "suite_b": suite_b,
        "dev_confirm": dev_confirm,
        "dev_all5": suite_a + suite_b + dev_confirm,
    }


def _print_report(report: dict[str, Any]) -> None:
    hdr = (
        f"{'Model':22} {'WinAcc':>6} {'MacF1':>6} "
        f"{'AdjP':>6} {'AdjR':>6} {'AdjF1':>6} "
        f"{'WireP':>6} {'WireR':>6} {'WireF1':>6} "
        f"{'F1@.25':>6} {'F1@.50':>6} {'Edit':>6} "
        f"{'A->W':>5} {'W->A':>5}"
    )
    order = ("real13_heads_only", "real24_heads_only")
    for dec, title in (("viterbi", "VITERBI (s=2.0, o=1.0, bg=0.5, conf=0.35, min=1.0s)"), ("threshold", "THRESHOLD")):
        for split in ("suite_a", "suite_b", "dev_confirm", "dev_all5"):
            print(f"\n=== {title} :: {split.upper()} ===", flush=True)
            print(hdr, flush=True)
            print("-" * len(hdr), flush=True)
            for name in order:
                m = report["models"][name]["metrics"][dec][split]
                print(ablate._fmt_metrics_row(name, m).replace(f"{name:28}", f"{name:22}", 1), flush=True)

    print("\n=== PER-VIDEO :: VITERBI ===", flush=True)
    for vid in report["splits"]["dev_all5"]:
        print(f"\n[{vid}]", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in order:
            m = report["models"][name]["metrics"]["viterbi"]["dev_all5"]["per_video"][vid]
            print(ablate._fmt_metrics_row(name, m).replace(f"{name:28}", f"{name:22}", 1), flush=True)

    print("\n=== PRE-DECODE MARGINS (adjust - wire: mean / med / frac>0) ===", flush=True)
    mhdr = f"{'Model / Split':32} {'adjust_interior':>20} {'adjust_boundary':>20} {'wire_interior':>20}"
    print(mhdr, flush=True)
    print("-" * len(mhdr), flush=True)
    for split in ("suite_a", "suite_b", "dev_confirm", "dev_all5"):
        for name in order:
            mg = report["models"][name]["margins"][split]["aggregate"]
            print(
                f"{name + ' / ' + split:32} {ablate._fmt_margin_cell(mg['adjust_interior']):>20} "
                f"{ablate._fmt_margin_cell(mg['adjust_boundary']):>20} {ablate._fmt_margin_cell(mg['wire_interior']):>20}",
                flush=True,
            )


def main() -> int:
    started = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged_ann = merge_and_verify_dataset()

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = round_data.LazyBackbone(semantic.BACKBONE, device)
    try:
        ann_train, annotated, pend_train, pendulum = round_data.load_frozen_dataset(backbone, device)
        public_train, public_non_train = round_data.load_new_electricity_dataset(
            ANN_REAL24, FEAT_REAL24, backbone, device,
        )
    finally:
        backbone.release()
    sim = round_data.load_sim_electricity_dataset(mstcn.DEFAULT_SIM_DIR, mstcn.DEFAULT_SIM_FEATURES, device)

    frozen_train, frozen_test = ann_train + pend_train, annotated + pendulum
    eval_joint.validate_isolation(frozen_train, frozen_test, public_train, public_non_train, sim)
    assert len(frozen_train) == 74, f"Expected 74 frozen train videos, got {len(frozen_train)}"
    assert len(public_train) == 24, f"Expected 24 real electricity train videos, got {len(public_train)}"
    assert len(public_non_train) == 4, f"Expected 4 non-train electricity videos, got {len(public_non_train)}"
    assert len(sim) == SIM_COUNT, f"Expected {SIM_COUNT} sim videos, got {len(sim)}"

    train_groups = (
        (frozen_train, round_data.FROZEN_DINO_FEATURES),
        (public_train, FEAT_REAL24 / "dino"),
        (sim, mstcn.DEFAULT_SIM_FEATURES / "dino"),
    )
    train_all = frozen_train + public_train + sim
    manifest_args = SimpleNamespace(
        sim_weight=SIM_WEIGHT,
        stratified_real_ratio=STRATIFIED_REAL_RATIO,
        real_only_stats=REAL_ONLY_STATS,
        head_steps=HEAD_STEPS,
    )
    manifest = eval_joint.head_manifest(manifest_args, train_groups)
    train_inputs = round_data.DinoInputs()
    for videos, directory in train_groups:
        train_inputs.add_many(videos, directory)

    print(
        f"[STEP 2] device={device} frozen={len(frozen_train)} real_elec={len(public_train)} sim={len(sim)} "
        f"strat={STRATIFIED_REAL_RATIO} sim_w={SIM_WEIGHT} real_only_stats={REAL_ONLY_STATS} steps={HEAD_STEPS}",
        flush=True,
    )
    real24_heads = train_or_resume_real24_heads(
        REAL24_HEADS_DIR, manifest, train_all, train_inputs, device, {v["source"] for v in sim},
    )
    real13_heads = _load_heads(REAL13_HEADS_DIR, device)

    dev_splits = _load_dev_videos_stride1(merged_ann, device)
    dev_all5 = dev_splits["dev_all5"]
    eval_inputs = round_data.DinoInputs()
    eval_inputs.add_many(dev_splits["suite_a"], round_data.FROZEN_DINO_FEATURES)
    eval_inputs.add_many(dev_splits["suite_b"] + dev_splits["dev_confirm"], FEAT_REAL24 / "dino")

    pred_times_by_vid = {v["id"]: eval_joint.served_times(v) for v in dev_all5}
    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})
    thresh_fn = mstcn.make_served_postprocess_fn(semantic.ACTIONS, served.MSTCN2_POSTPROCESS_DEFAULTS)
    decoders = {
        "viterbi": lambda probs, times, proto, allow: tve.viterbi_protocol_decode(
            probs, times, semantic.ACTIONS, proto, return_states=True, **ablate.VITERBI_PARAMS,
        ),
        "threshold": lambda probs, times, proto, allow: thresh_fn(probs, times, allow),
    }

    models_report: dict[str, Any] = {}
    for name, heads in (("real13_heads_only", real13_heads), ("real24_heads_only", real24_heads)):
        predict = round_data.make_before_predictors(heads["rgb"], heads, eval_inputs, device)["before_deployed_blend"]
        probs_by_vid = {
            v["id"]: predict({**v, "times": pred_times_by_vid[v["id"]]})
            for v in dev_all5
        }
        metrics_by_dec: dict[str, Any] = {}
        for dec_name, dec_fn in decoders.items():
            metrics_by_dec[dec_name] = {
                split_name: ablate.evaluate_split_full(
                    split_vids, probs_by_vid, pred_times_by_vid,
                    actions=semantic.ACTIONS, decode_fn=dec_fn, protocol=protocol, allowed=allowed,
                )[0]
                for split_name, split_vids in dev_splits.items()
            }
        margins_by_split = {
            split_name: ablate.compute_margin_stats(split_vids, probs_by_vid, pred_times_by_vid, semantic.ACTIONS)
            for split_name, split_vids in dev_splits.items()
        }
        models_report[name] = {"metrics": metrics_by_dec, "margins": margins_by_split}

    report = {
        "training_manifest": manifest,
        "fusion": {"rgb": 0.42, "dino": 0.29, "dinohand": 0.29, "temperature": 0.9, "w_mstcn2": 0.0},
        "decoders": {"viterbi": ablate.VITERBI_PARAMS, "threshold": served.MSTCN2_POSTPROCESS_DEFAULTS.as_dict()},
        "splits": {k: [v["id"] for v in vids] for k, vids in dev_splits.items()},
        "models": models_report,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    round_data.write_json_atomic(REPORT_PATH, report)
    _print_report(report)
    print(f"\n[REPORT] {REPORT_PATH} (elapsed={report['elapsed_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
