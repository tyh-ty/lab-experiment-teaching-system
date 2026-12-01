"""Retrain electricity window heads and benchmark their fusion with the saved 100-sim MS-TCN++."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

import run_electricity_b3d100_mstcn2 as mstcn
import train_universal_electricity_round as round_data
from experiment_evaluation import MIN_EVIDENCE_SECONDS, build_protocol, evaluate_experiment
from mstcn2_model import FrameFeatureStore
import predict_universal_video as served

semantic = round_data.semantic
seg = round_data.seg
steps = round_data.steps_mod
tve = mstcn.tve
ROOT = round_data.ROOT
SEEDS = 5
JOINT_BLEND = 0.50
REDOX_ID = "BV1xa1hYHE6C"
BEFORE = "before_deployed_mstcn2"
JOINT = "after_joint"
SCORE_GAP = "mean_score_gap"
GUARD_METRICS = (
    "pendulum_excluding_suspect_sources", "other", "other_restricted_to_experiment",
    "redox_page_accuracy", "old_step", "grounded_step", "f1@0.25", SCORE_GAP,
)
Predict = Callable[[dict], np.ndarray]
Decode = Callable[[np.ndarray, np.ndarray, dict, list[str]], tuple[list[dict], np.ndarray]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=mstcn.DEFAULT_PUBLIC_ANNOTATIONS)
    parser.add_argument("--public-features", "--features", type=Path, default=mstcn.DEFAULT_PUBLIC_FEATURES)
    parser.add_argument("--sim-dir", type=Path, default=mstcn.DEFAULT_SIM_DIR)
    parser.add_argument("--sim-features", type=Path, default=mstcn.DEFAULT_SIM_FEATURES)
    parser.add_argument(
        "--sim-count",
        type=int,
        default=0,
        help="Expected number of complete simulation videos (0 = auto-match loaded dataset).",
    )
    parser.add_argument("--sim-weight", type=float, choices=(0.25, 0.35), default=0.35)
    parser.add_argument(
        "--stratified-real-ratio",
        type=float,
        default=0.0,
        help="When > 0, balance classes within real and sim domains separately and allocate this weight share to real windows.",
    )
    parser.add_argument(
        "--real-only-stats",
        action="store_true",
        help="Compute window-head normalization mean/std from real training windows only.",
    )
    parser.add_argument(
        "--head-steps",
        type=int,
        default=None,
        help="Optional fixed optimizer steps per window head (default: scale with dataset size).",
    )
    parser.add_argument("--mstcn2-dir", type=Path, default=mstcn.DEFAULT_OUTPUT_DIR,
                        help="Saved model directory or parent containing the weight-specific model directories.")
    parser.add_argument("--output", type=Path,
                        help="Defaults to output/electricity-b3d100-joint-<weight tag>.")
    return parser


def resolve_mstcn2_dir(directory: Path, sim_weight: float) -> Path:
    if not (directory / "config.json").is_file():
        directory = directory / f"model-mstcn2-{mstcn.sim_weight_tag(sim_weight)}"
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("sim_weight") != sim_weight:
        raise ValueError(f"{directory}: expected sim_weight={sim_weight}, found {config.get('sim_weight')}")
    return directory


def check_members(directory: Path, prefix: str = "member") -> None:
    expected = {f"{prefix}-{index}.safetensors" for index in range(SEEDS)}
    for name in sorted(expected):
        for filename in (name, name.replace(".safetensors", "-normalization.npz")):
            if not (directory / filename).is_file():
                raise FileNotFoundError(directory / filename)
    if {path.name for path in directory.glob(f"{prefix}-*.safetensors")} != expected:
        raise ValueError(f"{directory}: expected exactly {SEEDS} {prefix} checkpoints")


def resolve_expected_sim_count(sim_count: int, loaded_sim_count: int) -> int:
    if isinstance(sim_count, bool) or not isinstance(sim_count, int) or sim_count < 0:
        raise ValueError(f"--sim-count must be a non-negative integer, got {sim_count!r}")
    expected = sim_count if sim_count > 0 else loaded_sim_count
    if expected <= 0:
        raise ValueError("Expected at least 1 complete simulation training video")
    return expected


def load_mstcn2_config(
    directory: Path,
    sim_weight: float | None = None,
    *,
    expected_sim_count: int | None = None,
    expected_sim_video_ids: Sequence[str] | None = None,
    stratified_real_ratio: float | None = None,
    real_only_stats: bool | None = None,
) -> dict:
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("actions") != semantic.ACTIONS or config.get("arch") != "mstcn2":
        raise ValueError(f"{directory}: incompatible MS-TCN++ architecture or action vocabulary")
    if config.get("feature_set") != "dino_hand_rgb":
        raise ValueError(f"{directory}: expected dino_hand_rgb feature set")
    if sim_weight is not None:
        cfg_sim_weight = config.get("sim_weight")
        if cfg_sim_weight is None or not math.isclose(float(cfg_sim_weight), float(sim_weight), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{directory}: expected sim_weight={sim_weight}, found {cfg_sim_weight}")
        cfg_sim_videos = config.get("sim_videos")
        if expected_sim_count is not None:
            if isinstance(expected_sim_count, bool) or not isinstance(expected_sim_count, int) or expected_sim_count <= 0:
                raise ValueError(f"expected_sim_count must be a positive integer, got {expected_sim_count!r}")
            if cfg_sim_videos != expected_sim_count:
                raise ValueError(f"{directory}: expected sim_videos={expected_sim_count}, found {cfg_sim_videos}")
        elif isinstance(cfg_sim_videos, bool) or not isinstance(cfg_sim_videos, int) or cfg_sim_videos <= 0:
            raise ValueError(f"{directory}: invalid sim_videos={cfg_sim_videos!r}")
        if "sim_video_ids" in config:
            cfg_sim_ids = config["sim_video_ids"]
            if expected_sim_count is not None and len(cfg_sim_ids) != expected_sim_count:
                raise ValueError(f"{directory}: expected {expected_sim_count} sim_video_ids, found {len(cfg_sim_ids)}")
            if expected_sim_video_ids is not None and sorted(cfg_sim_ids) != sorted(expected_sim_video_ids):
                raise ValueError(f"{directory}: sim_video_ids mismatch with loaded simulation dataset")
        if stratified_real_ratio is not None:
            cfg_ratio = float(config.get("stratified_real_ratio", 0.0))
            if not math.isclose(cfg_ratio, float(stratified_real_ratio), rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"{directory}: expected stratified_real_ratio={stratified_real_ratio}, found {cfg_ratio}"
                )
        if real_only_stats is not None:
            cfg_real_only = bool(config.get("real_only_stats", False))
            if cfg_real_only != bool(real_only_stats):
                raise ValueError(
                    f"{directory}: expected real_only_stats={bool(real_only_stats)}, found {cfg_real_only}"
                )
    check_members(directory)
    return config


def validate_isolation(
    frozen_train: list[dict], frozen_test: list[dict], new_train: list[dict],
    new_holdout: list[dict], sim: list[dict],
) -> None:
    train = frozen_train + new_train + sim
    holdout = frozen_test + new_holdout
    round_data.assert_source_isolation(
        frozen_train + frozen_test, new_train, new_holdout, train, holdout, sim_videos=sim,
    )
    train_ids = {v["id"] for v in train}
    held_ids = {v["id"] for v in holdout}
    if train_ids & held_ids or len(held_ids) != len(holdout):
        raise ValueError("Holdout video IDs must be unique and absent from training")


def check_mstcn2_provenance(directory: Path, new_train: list[dict], new_test: list[dict], sim: list[dict]) -> str | None:
    report_path = directory.parent / "report.json"
    if not report_path.is_file():
        return None
    datasets = json.loads(report_path.read_text(encoding="utf-8"))["datasets"]
    for key, videos in (
        ("new_public_train_videos", new_train), ("new_public_holdout_videos", new_test),
        ("sim_complete_videos", sim),
    ):
        if sorted(datasets[key]) != sorted(video["id"] for video in videos):
            raise ValueError(f"{report_path}: MS-TCN++ split mismatch for {key}")
    return str(report_path)


def head_manifest(args: argparse.Namespace, train_groups: Sequence[tuple[list[dict], Path]]) -> dict:
    digest = hashlib.sha256()
    for videos, dino_dir in train_groups:
        for video in videos:
            dino_file = dino_dir / f"{video['id']}.npz"
            stat = dino_file.stat()
            rgb = np.ascontiguousarray(video["rgb"])
            metadata = (video["id"], video["source"], rgb.shape, rgb.dtype.str,
                        str(dino_file.resolve()), stat.st_size, stat.st_mtime_ns)
            digest.update(json.dumps(metadata).encode("utf-8"))
            for array in (rgb, video["labels"], video["times"]):
                digest.update(np.ascontiguousarray(array))
    manifest = {
        "version": 1, "sim_weight": args.sim_weight,
        "seeds": [seg.SEED + index for index in range(SEEDS)], "training_sha256": digest.hexdigest(),
    }
    stratified_real_ratio = float(getattr(args, "stratified_real_ratio", 0.0))
    real_only_stats = bool(getattr(args, "real_only_stats", False))
    if not math.isfinite(stratified_real_ratio) or not (0.0 <= stratified_real_ratio <= 1.0):
        raise ValueError(f"--stratified-real-ratio must be finite and in [0.0, 1.0], got {stratified_real_ratio}")
    if stratified_real_ratio > 0.0:
        manifest["stratified_real_ratio"] = stratified_real_ratio
    if real_only_stats:
        manifest["real_only_stats"] = True
    head_steps = getattr(args, "head_steps", None)
    if head_steps is not None:
        if isinstance(head_steps, bool) or not isinstance(head_steps, int) or head_steps <= 0:
            raise ValueError(f"--head-steps must be a positive integer, got {head_steps!r}")
        manifest["head_steps"] = head_steps
    return manifest


def check_head_files(directory: Path) -> None:
    for subdir, prefixes in (("universal-v3", ("member",)), ("dino-candidate", ("dino-member", "dinohand-member"))):
        model_dir = directory / subdir
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if config.get("actions") != semantic.ACTIONS:
            raise ValueError(f"{model_dir}: action vocabulary mismatch")
        for prefix in prefixes:
            check_members(model_dir, prefix)


def train_or_load_heads(
    output: Path, manifest: dict, train: list[dict], make_inputs: Callable[[], round_data.DinoInputs],
    device: torch.device, sim_sources: set[str],
) -> dict[str, list]:
    heads = output / "heads"
    if heads.exists():
        marker = heads / "training_manifest.json"
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{heads}: missing or incompatible training manifest. Use a different --output.")
        check_head_files(heads)
        rgb, _ = round_data.load_members(heads / "universal-v3", device)
        dino = {arm: round_data.load_arm(heads / "dino-candidate", arm, device) for arm in ("dino", "dinohand")}
        print(f"[RESUME] loaded {heads}", flush=True)
        return {"rgb": rgb, **dino}

    # Publish the directory only after all three arms and their manifest have been saved.
    train_options: dict = {
        "sim_sources": sim_sources,
        "sim_weight": manifest["sim_weight"],
        "save_model_subdir": "heads",
    }
    if manifest.get("stratified_real_ratio", 0.0) > 0.0:
        train_options["stratified_real_ratio"] = manifest["stratified_real_ratio"]
    if manifest.get("real_only_stats", False):
        train_options["real_only_stats"] = True
    if manifest.get("head_steps") is not None:
        train_options["fixed_steps"] = manifest["head_steps"]
    with TemporaryDirectory(prefix=".heads-", dir=output) as temporary:
        stage = Path(temporary)
        round_data.train_after_models(
            train, make_inputs(), device, SEEDS, stage,
            **train_options,
        )
        check_head_files(stage / "heads")
        round_data.write_json_atomic(stage / "heads/training_manifest.json", manifest)
        (stage / "heads").rename(heads)
    # Use the same exported weights and inference path on both fresh and resumed runs.
    return train_or_load_heads(output, manifest, train, make_inputs, device, sim_sources)


def make_tcn_predictor(directory: Path, config: dict, store: FrameFeatureStore, device: torch.device) -> Predict:
    members = [mstcn.load_mstcn2_member(directory, index, len(semantic.ACTIONS), config, device)
               for index in range(SEEDS)]
    cache: dict[int, np.ndarray] = {}

    def predict(video: dict) -> np.ndarray:
        rgb = video["rgb"]
        key = id(rgb)
        if key not in cache:
            cache[key] = seg.segment_probabilities(members, rgb, device, feature_store=store)
        return cache[key][seg.window_frames(video["times"], len(rgb))]

    return predict


def make_variants(old_heads: Predict, new_heads: Predict, old_tcn: Predict, new_tcn: Predict,
                  deployed_blend: float) -> dict[str, Predict]:
    return {
        BEFORE: lambda video: deployed_blend * old_tcn(video) + (1 - deployed_blend) * old_heads(video),
        "after_heads_only": new_heads,
        "after_mstcn2_only": lambda video: JOINT_BLEND * new_tcn(video) + (1 - JOINT_BLEND) * old_heads(video),
        JOINT: lambda video: JOINT_BLEND * new_tcn(video) + (1 - JOINT_BLEND) * new_heads(video),
    }


def make_decoders() -> dict[str, Decode]:
    threshold = mstcn.make_served_postprocess_fn(semantic.ACTIONS, served.MSTCN2_POSTPROCESS_DEFAULTS)

    def decode_threshold(probs: np.ndarray, times: np.ndarray, protocol: dict, allowed: list[str]):
        return threshold(probs, times, allowed)

    def decode_viterbi(probs: np.ndarray, times: np.ndarray, protocol: dict, allowed: list[str]):
        return tve.viterbi_protocol_decode(
            probs, times, semantic.ACTIONS, protocol, return_states=True, **served.VITERBI_GATED_PARAMS,
        )

    return {"threshold": decode_threshold, "viterbi": decode_viterbi}


def served_times(video: dict) -> np.ndarray:
    times = served.window_times(len(video["rgb"]))
    if not len(times):
        raise ValueError(f"{video['id']}: no serving windows")
    return times


def evaluate_electricity(suite_a: list[dict], suite_b: list[dict], predict: Predict, decode: Decode) -> dict:
    protocol = build_protocol("electricity")
    suites = {"suite_a": ("suite_a_bv1do4y1f7vu", suite_a), "suite_b": ("suite_b_new_electricity_holdout", suite_b)}
    return {
        key: mstcn.evaluate_suite_time_grounded(
            name, videos, actions=semantic.ACTIONS, predict_probs=predict, pred_times_fn=served_times,
            postprocess_fn=lambda probs, times, allowed: decode(probs, times, protocol, allowed),
        )
        for key, (name, videos) in suites.items()
    }


def evaluate_window_groups(annotated: list[dict], pendulum: list[dict], predict: Predict) -> dict:
    actions = semantic.ACTIONS
    keep = [actions.index(action) for action in semantic.PENDULUM_TO_ACTION.values()]
    pend_pairs = []
    for video in pendulum:
        if video["source"] not in seg.SUSPECT_SOURCES:
            probs = predict(video)
            masked = np.zeros_like(probs)
            masked[:, keep] = probs[:, keep]
            pend_pairs.append((video["labels"], masked))

    raw_pairs, restricted_pairs = [], []
    for video in annotated:
        if video["id"] == semantic.SAME_SESSION:
            continue
        probs = predict(video)
        raw_pairs.append((video["labels"], probs))
        experiment = steps.EXPERIMENT_BY_VIDEO.get(video["id"])
        if experiment:
            restricted_pairs.append((video["labels"], served.restrict(probs, actions, seg.allowed_for(experiment))))

    groups = zip(GUARD_METRICS[:3], (pend_pairs, raw_pairs, restricted_pairs), strict=True)
    return {
        name: seg.score(np.concatenate([y for y, _ in pairs]), np.concatenate([p for _, p in pairs]))
        for name, pairs in groups
    }


def assessable_holdout(annotated: list[dict], pendulum: list[dict]) -> list[tuple[dict, str]]:
    items = [(video, steps.EXPERIMENT_BY_VIDEO[video["id"]])
             for video in annotated if video["id"] in steps.EXPERIMENT_BY_VIDEO]
    return items + [(video, "mechanics") for video in pendulum]


def evaluate_guard(items: list[tuple[dict, str]], window_groups: dict, predict: Predict, decode: Decode) -> dict:
    records, scores = [], []
    for video, experiment in items:
        protocol = build_protocol(experiment)
        times = served_times(video)
        probs = predict({**video, "times": times})
        observations, states = decode(probs, times, protocol, seg.allowed_for(experiment))
        gt = tve.labels_to_segments(video["labels"], video["times"], semantic.ACTIONS)
        rec = tve._evaluate_single_video_record(
            video["id"], experiment, protocol, video["labels"], video["times"], gt, observations, states, times,
        )
        records.append(rec)

        page_score = evaluate_experiment(protocol, observations, {"name": "universal"})["overallScore"]
        assessable = [step for step in protocol["steps"] if step["acceptedLabels"]]
        earned = sum(step["maxScore"] for step in assessable
                     if steps.truth_seconds(video, step["acceptedLabels"]) >= MIN_EVIDENCE_SECONDS)
        maximum = sum(step["maxScore"] for step in assessable)
        scores.append({"video": video["id"], "auto_score": page_score,
                       "label_score": round(earned / maximum * 100) if maximum else None, "steps": []})

    totals = tve.aggregate_video_evaluations(records)
    redox = next(record for record in records if record["video"] == REDOX_ID)
    return {
        **totals,
        "window_groups": window_groups,
        "metrics": {
            **{name: result["accuracy"] for name, result in window_groups.items()},
            "redox_page_accuracy": redox["window_acc"],
            "old_step": totals["legacy_step"]["agreement"],
            "grounded_step": totals["grounded_step"]["agreement"],
            "f1@0.25": totals["f1_micro"]["f1@0.25"]["f1"],
            SCORE_GAP: steps.summarize(scores)[SCORE_GAP],
        },
        "scored_video_ids": [row["video"] for row in scores if row["auto_score"] is not None and row["label_score"] is not None],
        "per_video": [
            {**tve._serialize_video_record(rec), "auto_score": row["auto_score"], "label_score": row["label_score"]}
            for rec, row in zip(records, scores, strict=True)
        ],
    }


def compare_guard(before: dict, after: dict) -> dict:
    if any((item["videos"], item["total_steps"]) != (19, 78) for item in (before, after)):
        raise ValueError("The global holdout must contain 19 videos and 78 assessable steps")
    rows = {}
    for metric in GUARD_METRICS:
        base, candidate = before["metrics"][metric], after["metrics"][metric]
        delta = candidate - base if all(v is not None and math.isfinite(v) for v in (base, candidate)) else None
        passed = delta is not None and (delta <= 0 if metric == SCORE_GAP else delta >= 0)
        rows[metric] = {"before": base, "after": candidate, "delta": delta, "passed": passed}
    lost = sorted(set(before["scored_video_ids"]) - set(after["scored_video_ids"]))
    return {"passed": not lost and all(row["passed"] for row in rows.values()),
            "metrics": rows, "lost_scored_video_ids": lost}


def print_tables(variants: dict, guards: dict) -> None:
    for suite in ("suite_a", "suite_b"):
        print(f"\n{suite.upper()}", flush=True)
        print(f"{'Variant / decoder':40} {'WinAcc':>7} {'F1@.10':>7} {'F1@.25':>7} {'F1@.50':>7} "
              f"{'Edit':>7} {'GrdRec':>7} {'WireR':>7} {'AdjR':>7} {'ReadR':>7} {'ReadSec':>8}")
        for variant, decoded in variants.items():
            for decoder, suites in decoded.items():
                row = suites[suite]
                recalls = row["key_action_window_recalls"]
                values = [
                    row["window_acc"], *(row["f1_micro"][f"f1@{t:.2f}"]["f1"] for t in tve.DEFAULT_THRESHOLDS),
                    row["edit_score"], row["time_grounded_step_metrics"]["grounded"]["recall"],
                    *(recalls[action]["recall"] for action in mstcn.KEY_ELECTRICITY_ACTIONS),
                ]
                columns = " ".join(f"{v:7.2%}" if v is not None else f"{'n/a':>7}" for v in values)
                print(f"{variant + ' / ' + decoder:40} {columns} {row['read_instrument_pred_seconds']:8.2f}")

    print("\nGLOBAL GUARD (19 videos / 78 steps)", flush=True)
    for decoder, guard in guards.items():
        status = "PASS" if guard["passed"] else "FAIL"
        print(f"\n{JOINT} / {decoder}: {status}")
        print(f"{'Metric':38} {'Deployed':>10} {'Joint':>10} {'Delta':>10} {'Gate':>6}")
        for metric, row in guard["metrics"].items():
            values = [row[key] for key in ("before", "after", "delta")]
            columns = " ".join(f"{v:10.4f}" if v is not None else f"{'n/a':>10}" for v in values)
            print(f"{metric:38} {columns} {'PASS' if row['passed'] else 'FAIL':>6}")
        if guard["lost_scored_video_ids"]:
            print("Lost page scores:", ", ".join(guard["lost_scored_video_ids"]))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not math.isfinite(args.stratified_real_ratio) or not (0.0 <= args.stratified_real_ratio <= 1.0):
        raise ValueError(f"--stratified-real-ratio must be finite and in [0.0, 1.0], got {args.stratified_real_ratio}")
    if args.sim_count < 0:
        raise ValueError(f"--sim-count must be >= 0, got {args.sim_count}")
    if args.head_steps is not None and args.head_steps <= 0:
        raise ValueError(f"--head-steps must be a positive integer, got {args.head_steps}")
    started = time.monotonic()
    tag = mstcn.sim_weight_tag(args.sim_weight)
    output = (args.output or ROOT / f"output/electricity-b3d100-joint-{tag}").resolve()
    if any(output.is_relative_to(ROOT / path) for path in ("backend/models", "ml/config")):
        raise ValueError("--output must be outside backend/models and ml/config")
    candidate_dir = resolve_mstcn2_dir(args.mstcn2_dir, args.sim_weight)
    candidate_cfg = load_mstcn2_config(
        candidate_dir,
        args.sim_weight,
        expected_sim_count=args.sim_count or None,
        stratified_real_ratio=args.stratified_real_ratio,
        real_only_stats=args.real_only_stats,
    )
    deployed_cfg = load_mstcn2_config(served.MSTCN2_MODEL_DIR)
    if served.BLEND_DEFAULTS.mode != "v3_dino_mstcn2" or served.BLEND_DEFAULTS.redox_bg_adaptive:
        raise ValueError("The deployed fixed-blend MS-TCN++ baseline is required")

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = round_data.LazyBackbone(semantic.BACKBONE, device)
    try:
        ann_train, annotated, pend_train, pendulum = round_data.load_frozen_dataset(backbone, device)
        public_train, suite_b = round_data.load_new_electricity_dataset(
            args.annotations, args.public_features, backbone, device,
        )
    finally:
        backbone.release()
    sim = round_data.load_sim_electricity_dataset(args.sim_dir, args.sim_features, device)
    frozen_train, frozen_test = ann_train + pend_train, annotated + pendulum
    validate_isolation(frozen_train, frozen_test, public_train, suite_b, sim)
    suite_a = [v for v in annotated if v["id"] == round_data.ELECTRICITY_FROZEN_ID]
    items = assessable_holdout(annotated, pendulum)
    expected_sim_count = resolve_expected_sim_count(args.sim_count, len(sim))
    if len(public_train) < 6 or (len(sim), len(suite_a), len(suite_b), len(items)) != (expected_sim_count, 1, 2, 19):
        raise ValueError(
            f"Expected >=6 public and {expected_sim_count} sim training videos, 1 Suite A, 2 Suite B and 19 global holdouts; "
            f"got {(len(public_train), len(sim), len(suite_a), len(suite_b), len(items))}"
        )
    candidate_cfg = load_mstcn2_config(
        candidate_dir,
        args.sim_weight,
        expected_sim_count=expected_sim_count,
        expected_sim_video_ids=[v["id"] for v in sim],
        stratified_real_ratio=args.stratified_real_ratio,
        real_only_stats=args.real_only_stats,
    )
    provenance = check_mstcn2_provenance(candidate_dir, public_train, suite_b, sim)

    train_groups = ((frozen_train, round_data.FROZEN_DINO_FEATURES),
                    (public_train, args.public_features / "dino"), (sim, args.sim_features / "dino"))
    eval_groups = ((frozen_test, round_data.FROZEN_DINO_FEATURES), (suite_b, args.public_features / "dino"))
    train = frozen_train + public_train + sim
    manifest = head_manifest(args, train_groups)

    def make_inputs() -> round_data.DinoInputs:
        inputs = round_data.DinoInputs()
        for videos, directory in train_groups:
            inputs.add_many(videos, directory)
        return inputs

    print(
        f"[DATA] device={device} frozen={len(frozen_train)} public=6 sim={len(sim)} weight={args.sim_weight} "
        f"stratified_real_ratio={args.stratified_real_ratio} real_only_stats={args.real_only_stats} "
        f"head_steps={args.head_steps}",
        flush=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    heads = train_or_load_heads(output, manifest, train, make_inputs, device, {v["source"] for v in sim})
    # The exported RGB model is a serving-format Sequential. Use the round's serving predictor.
    inputs = round_data.DinoInputs()
    store = FrameFeatureStore(candidate_cfg["feature_set"], round_data.FROZEN_DINO_FEATURES)
    for videos, directory in eval_groups:
        inputs.add_many(videos, directory)
        mstcn.register_videos_with_dino_dir(store, videos, directory)
    old_rgb, old_actions = round_data.load_members(served.MODEL_DIR, device)
    if old_actions != semantic.ACTIONS:
        raise ValueError("Deployed window head action vocabulary mismatch")
    old_heads = seg.make_v3_dino_baseline(old_rgb, store, device, dino_dir=served.DINO_CANDIDATE_DIR)
    new_heads = round_data.make_before_predictors(heads["rgb"], heads, inputs, device)["before_deployed_blend"]
    old_tcn = make_tcn_predictor(served.MSTCN2_MODEL_DIR, deployed_cfg, store, device)
    new_tcn = make_tcn_predictor(candidate_dir, candidate_cfg, store, device)
    predictors = make_variants(old_heads, new_heads, old_tcn, new_tcn, served.DEFAULT_MSTCN2_BLEND_WEIGHT)

    decoders = make_decoders()
    variants = {}
    for name, predict in predictors.items():
        routes = decoders if name == JOINT else {"threshold": decoders["threshold"]}
        variants[name] = {key: evaluate_electricity(suite_a, suite_b, predict, decode)
                          for key, decode in routes.items()}
    before_groups = evaluate_window_groups(annotated, pendulum, predictors[BEFORE])
    after_groups = evaluate_window_groups(annotated, pendulum, predictors[JOINT])
    before = evaluate_guard(items, before_groups, predictors[BEFORE], decoders["threshold"])
    after = {key: evaluate_guard(items, after_groups, predictors[JOINT], decode) for key, decode in decoders.items()}
    acceptance = {key: compare_guard(before, result) for key, result in after.items()}

    report_path = output / "joint_report.json"
    round_data.write_json_atomic(report_path, {
        "training": manifest,
        "models": {"heads": str(output / "heads"), "mstcn2": str(candidate_dir.resolve()),
                   "mstcn2_split_report": provenance, "deployed_mstcn2": str(served.MSTCN2_MODEL_DIR),
                   "deployed_blend": served.DEFAULT_MSTCN2_BLEND_WEIGHT, "joint_blend": JOINT_BLEND},
        "decoders": {"threshold": served.MSTCN2_POSTPROCESS_DEFAULTS.as_dict(),
                     "viterbi": served.VITERBI_GATED_PARAMS},
        "datasets": {"frozen_train_count": len(frozen_train), "public_train": [v["id"] for v in public_train],
                     "sim_train": [v["id"] for v in sim], "global_holdout": [v["id"] for v, _ in items]},
        "variants": variants,
        "global_guard": {BEFORE: {"threshold": before}, JOINT: after, "acceptance": acceptance},
        "elapsed_seconds": round(time.monotonic() - started, 2),
    })
    print_tables(variants, acceptance)
    print(f"\n[REPORT] {report_path}", flush=True)
    return 0 if all(result["passed"] for result in acceptance.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
