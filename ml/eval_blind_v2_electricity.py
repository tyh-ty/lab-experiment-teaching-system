"""One-shot independent acceptance test on Blind v2 (3 unseen uploaders) for Real33 vs Real24.

Reuses loading, predictor, Viterbi decoding, and evaluation helpers directly from
ml/run_real33_experiment.py and ml/run_real24_mstcn2_5seed_and_blind_replay.py so
every metric definition is 100% identical to Blind v1.

Strictly read-only with respect to model checkpoints, configs, and annotations.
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

import eval_blind_test_electricity as blind_eval
import run_electricity_b3d100_mstcn2 as mstcn
import run_real24_mstcn2_5seed_and_blind_replay as r24_tcn
import run_real33_experiment as r33
import train_universal_electricity_round as round_data
from experiment_evaluation import build_protocol
from mstcn2_model import FrameFeatureStore

REPORT_PATH = r33.OUT_DIR / "blind_v2_acceptance_report.json"
WINDOW_DT_SECONDS = 0.1  # Exact stride=1 gt_times grid spacing from semantic.segment_video (10 Hz)
WIRE_F1_MAX_DROP = 0.02  # -2.0pp tolerance
F1_50_MAX_DROP = 0.02    # -2.0pp tolerance
WIRING_HEAVY_VIDEO = "BV1FK421Y7V3"


def _load_blind_v2_videos(
    annotations_path: Path, features_dir: Path, device: torch.device,
) -> list[dict[str, Any]]:
    """Load Blind v2 videos with stride=1 strictly from pre-extracted features (handles frames_5fps/<vid>)."""
    ann = json.loads(annotations_path.read_text(encoding="utf-8"))
    dataset_root = ROOT / ann["root"]
    sources_map = ann.get("sources", {})
    videos: list[dict[str, Any]] = []
    with round_data.strict_rgb_cache(features_dir / "rgb"):
        for rel_key, segments in ann["videos"].items():
            vid = Path(rel_key).name
            candidates = (
                dataset_root / rel_key / "frames_5fps",
                dataset_root / vid / "frames_5fps",
                dataset_root / "frames_5fps" / vid,
            )
            frames_dir = next((p for p in candidates if p.is_dir()), None)
            if frames_dir is None:
                raise FileNotFoundError(f"Missing frames_5fps for {vid} under {dataset_root}")
            if not (features_dir / "dino" / f"{vid}.npz").is_file():
                raise FileNotFoundError(f"Missing DINO features for {vid} in {features_dir / 'dino'}")
            source = sources_map.get(rel_key, sources_map.get(vid, vid))
            video = round_data.semantic.segment_video(vid, source, frames_dir, segments, None, device, stride=1)
            video["experiment"] = "electricity"
            if not len(video["labels"]):
                raise ValueError(f"{vid}: 0 labeled windows produced from {annotations_path}")
            videos.append(video)
    return videos


def _attach_false_adjust_rate(row: dict[str, Any], dt: float = WINDOW_DT_SECONDS) -> None:
    """Compute false-adjust duration (seconds) per minute of labeled wiring."""
    w_to_a = int(row["wire_to_adjust"])
    gt_wire_windows = int(row["wire_connect"]["support"])
    false_adj_sec = w_to_a * dt
    gt_wire_sec = gt_wire_windows * dt
    rate = (false_adj_sec / (gt_wire_sec / 60.0)) if gt_wire_sec > 0.0 else 0.0
    row["window_dt_seconds"] = float(dt)
    row["false_adj_seconds"] = float(false_adj_sec)
    row["gt_wire_seconds"] = float(gt_wire_sec)
    row["false_adj_sec_per_wire_min"] = float(rate)


def _evaluate_acceptance(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate predeclared acceptance criteria: real33_joint_w20 vs real24_joint_w20."""
    ctrl = results["real24_joint_w20"]["overall"]
    cand = results["real33_joint_w20"]["overall"]

    ctrl_adj, cand_adj = ctrl["adjust_instrument"]["f1"], cand["adjust_instrument"]["f1"]
    ctrl_wire, cand_wire = ctrl["wire_connect"]["f1"], cand["wire_connect"]["f1"]
    ctrl_f150, cand_f150 = ctrl["f1@0.50"], cand["f1@0.50"]

    c1_pass = bool(cand_adj > ctrl_adj)
    c2_pass = bool(cand_wire >= ctrl_wire - WIRE_F1_MAX_DROP)
    c3_pass = bool(cand_f150 >= ctrl_f150 - F1_50_MAX_DROP)
    accepted = bool(c1_pass and c2_pass and c3_pass)

    ctrl_wh = results["real24_joint_w20"]["per_video_by_id"][WIRING_HEAVY_VIDEO]
    cand_wh = results["real33_joint_w20"]["per_video_by_id"][WIRING_HEAVY_VIDEO]

    return {
        "candidate": "real33_joint_w20",
        "control": "real24_joint_w20",
        "verdict": "ACCEPT" if accepted else "REJECT",
        "passed": accepted,
        "criteria": {
            "pooled_adj_f1_strictly_greater": {
                "candidate": float(cand_adj),
                "control": float(ctrl_adj),
                "delta": float(cand_adj - ctrl_adj),
                "rule": "cand > ctrl",
                "passed": c1_pass,
            },
            "pooled_wire_f1_within_2pp": {
                "candidate": float(cand_wire),
                "control": float(ctrl_wire),
                "delta": float(cand_wire - ctrl_wire),
                "threshold": float(ctrl_wire - WIRE_F1_MAX_DROP),
                "rule": "cand >= ctrl - 0.02",
                "passed": c2_pass,
            },
            "pooled_f1_at_50_within_2pp": {
                "candidate": float(cand_f150),
                "control": float(ctrl_f150),
                "delta": float(cand_f150 - ctrl_f150),
                "threshold": float(ctrl_f150 - F1_50_MAX_DROP),
                "rule": "cand >= ctrl - 0.02",
                "passed": c3_pass,
            },
        },
        "false_adj_sec_per_wire_min": {
            "pooled": {
                "candidate": float(cand["false_adj_sec_per_wire_min"]),
                "control": float(ctrl["false_adj_sec_per_wire_min"]),
                "delta": float(cand["false_adj_sec_per_wire_min"] - ctrl["false_adj_sec_per_wire_min"]),
            },
            WIRING_HEAVY_VIDEO: {
                "candidate": float(cand_wh["false_adj_sec_per_wire_min"]),
                "control": float(ctrl_wh["false_adj_sec_per_wire_min"]),
                "delta": float(cand_wh["false_adj_sec_per_wire_min"] - ctrl_wh["false_adj_sec_per_wire_min"]),
            },
        },
    }


def _fmt_row(name: str, row: dict[str, Any]) -> str:
    adj, wire = row["adjust_instrument"], row["wire_connect"]
    return (
        f"{name:19} {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} "
        f"{row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit_score']:7.2%} "
        f"{adj['precision']:6.2%} {adj['recall']:6.2%} {adj['f1']:6.2%} "
        f"{wire['precision']:6.2%} {wire['recall']:6.2%} {wire['f1']:6.2%} "
        f"{row['adjust_to_wire']:4d} {row['wire_to_adjust']:4d} {row['false_adj_sec_per_wire_min']:7.2f}"
    )


def _print_report(report: dict[str, Any]) -> None:
    hdr = (
        f"{'Model':19} {'WinAcc':>7} {'MacF1':>7} {'GrdStp':>7} {'F1@.25':>7} {'F1@.50':>7} {'Edit':>7} "
        f"{'AdjP':>6} {'AdjR':>6} {'AdjF1':>6} {'WireP':>6} {'WireR':>6} {'WireF1':>6} "
        f"{'A->W':>4} {'W->A':>4} {'FA/WMin':>7}"
    )
    hdr_cls = f"{'Model':19} {'WireF1':>8} {'AdjF1':>8} {'ReadF1':>8} {'WritF1':>8} {'HandF1':>8} {'BgF1':>8}"
    results = report["results"]
    classes = r24_tcn.ELECTRICITY_CLASSES

    print("\n=== BLIND_V2 — POOLED OVERALL METRICS (42/29/29 T=0.9, delta=0.0, Viterbi s=2.0 o=1.0) ===", flush=True)
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in r33.MODEL_ORDER:
        print(_fmt_row(name, results[name]["overall"]), flush=True)

    print("\n=== BLIND_V2 — POOLED ALL-6-CLASS F1 ===", flush=True)
    print(hdr_cls, flush=True)
    print("-" * len(hdr_cls), flush=True)
    for name in r33.MODEL_ORDER:
        f1s = results[name]["overall"]["per_action_f1"]
        print(f"{name:19} " + " ".join(f"{f1s[c]:8.2%}" for c in classes), flush=True)

    print("\n=== BLIND_V2 — PER-VIDEO METRICS ===", flush=True)
    for vid in r33.EXPECTED_BLIND_V2:
        tag = " [wiring-heavy]" if vid == WIRING_HEAVY_VIDEO else ""
        ref = results[r33.MODEL_ORDER[0]]["per_video_by_id"][vid]
        print(f"\n-- {vid}{tag} (windows={ref['window_total']}, GT_wire={ref['gt_wire_seconds']:.1f}s) --", flush=True)
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in r33.MODEL_ORDER:
            print(_fmt_row(name, results[name]["per_video_by_id"][vid]), flush=True)
        print("  " + hdr_cls, flush=True)
        for name in r33.MODEL_ORDER:
            f1s = results[name]["per_video_by_id"][vid]["per_action_f1"]
            print("  " + f"{name:19} " + " ".join(f"{f1s[c]:8.2%}" for c in classes), flush=True)

    acc = report["acceptance"]
    print("\n=== BLIND_V2 — PREDECLARED ACCEPTANCE VERDICT (real33_joint_w20 vs real24_joint_w20) ===", flush=True)
    for cname, c in acc["criteria"].items():
        status = "PASS" if c["passed"] else "FAIL"
        print(
            f"  [{status}] {cname:32} cand={c['candidate']:7.2%} ctrl={c['control']:7.2%} "
            f"delta={c['delta']:+7.2%} ({c['rule']})",
            flush=True,
        )
    fa = acc["false_adj_sec_per_wire_min"]
    print(
        f"  [INFO] false_adj_sec_per_wire_min (pooled):      cand={fa['pooled']['candidate']:.2f}s/min "
        f"ctrl={fa['pooled']['control']:.2f}s/min delta={fa['pooled']['delta']:+.2f}s/min",
        flush=True,
    )
    print(
        f"  [INFO] false_adj_sec_per_wire_min ({WIRING_HEAVY_VIDEO}): cand={fa[WIRING_HEAVY_VIDEO]['candidate']:.2f}s/min "
        f"ctrl={fa[WIRING_HEAVY_VIDEO]['control']:.2f}s/min delta={fa[WIRING_HEAVY_VIDEO]['delta']:+.2f}s/min",
        flush=True,
    )
    print(f"\n>>> FINAL VERDICT: {acc['verdict']} <<<", flush=True)


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BLIND_V2] device={device}", flush=True)

    actions = round_data.semantic.ACTIONS
    protocol = build_protocol("electricity")
    allowed = sorted({lbl for step in protocol["steps"] for lbl in step["acceptedLabels"]})
    decode_o10 = r24_tcn.make_viterbi_decoder(actions, r33.VITERBI_O10)

    videos = _load_blind_v2_videos(r33.ANN_BLIND_V2, r33.FEAT_BATCH4, device)
    loaded_ids = [v["id"] for v in videos]
    if sorted(loaded_ids) != sorted(r33.EXPECTED_BLIND_V2):
        raise ValueError(f"Unexpected blind_v2 videos: {loaded_ids} (expected {r33.EXPECTED_BLIND_V2})")
    for v in videos:
        dt = float(np.median(np.diff(np.asarray(v["times"], dtype=np.float64))))
        if not np.isclose(dt, WINDOW_DT_SECONDS, atol=1e-6):
            raise ValueError(f"{v['id']}: expected dt={WINDOW_DT_SECONDS}s, got {dt}s")

    dino_dir = r33.FEAT_BATCH4 / "dino"
    dino_inputs = round_data.DinoInputs()
    dino_inputs.add_many(videos, dino_dir)
    store = FrameFeatureStore(r33.FEATURE_SET, dino_dir)
    mstcn.register_videos_with_dino_dir(store, videos, dino_dir)
    predictors = r33._build_four_predictors(dino_inputs, store, device)

    results: dict[str, dict[str, Any]] = {}
    for name in r33.MODEL_ORDER:
        ts = time.monotonic()
        res = r24_tcn.evaluate_blind_row_detailed(
            name, videos, actions=actions, predict_probs=predictors[name],
            decode_fn=decode_o10, protocol=protocol, allowed=allowed,
        )
        _attach_false_adjust_rate(res["overall"])
        for vrow in res["per_video"]:
            _attach_false_adjust_rate(vrow)
        results[name] = res
        print(f"[BLIND_V2] evaluated {name} in {time.monotonic() - ts:.2f}s", flush=True)

    report = {
        "benchmark": "blind_v2_electricity_one_shot_acceptance",
        "annotations": str(r33.ANN_BLIND_V2.resolve()),
        "features_dir": str(r33.FEAT_BATCH4.resolve()),
        "videos": loaded_ids,
        "classes": list(r24_tcn.ELECTRICITY_CLASSES),
        "window_dt_seconds": WINDOW_DT_SECONDS,
        "recipe": {
            "head_weights": list(r24_tcn.HEAD_WEIGHTS),
            "head_temperature": r24_tcn.HEAD_TEMPERATURE,
            "delta": 0.0,
            "joint_tcn_weight": r33.W_JOINT,
            "viterbi": r33.VITERBI_O10,
        },
        "models": {
            "real24_heads_dir": str(r33.REAL24_HEADS_DIR.resolve()),
            "real24_mstcn2_dir": str(r33.REAL24_MSTCN2_DIR.resolve()),
            "real33_heads_dir": str(r33.REAL33_HEADS_DIR.resolve()),
            "real33_mstcn2_dir": str(r33.REAL33_MSTCN2_DIR.resolve()),
        },
        "results": results,
        "acceptance": _evaluate_acceptance(results),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    blind_eval.write_json_atomic(REPORT_PATH, report)
    _print_report(report)
    print(f"\n[BLIND_V2] saved report -> {REPORT_PATH} ({report['elapsed_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
