"""Research-only adaptation of a known failure source with isolated time holdout.

AI visual labels are not teacher gold. Six public sources are evaluated only
after selection as known regression diagnostics, never for checkpoint selection.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from package_pendulum_rgb_candidate import (
    Candidate,
    context_indices,
    digest,
    export_and_verify,
    load_candidate,
    read_json,
    write_json,
)
from package_pendulum_rgb_candidate import (
    metrics as public_metrics,
)
from predict_pendulum_rgb_video import ACTION_IDS, choose_context
from train_pendulum_action_model import read_segments

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "output/teaching-actions-20261031/pendulum-candidate/run-v2"
ANNOTATIONS = ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json"
OBSERVED = ROOT / "output/teaching-actions-20261031/uploaded-pendulum-check"
SEED = 20261031
GAP_SIDE_SECONDS = 1.8
ALLOWED = {
    "measure_length",
    "measure_diameter",
    "release_timing",
    "observe_timing",
    "unknown",
}


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def validate_annotations(data: dict[str, Any]) -> None:
    require(
        data.get("training_permission") == "research_known_source_adaptation_only",
        "Known-source research permission is required",
    )
    require(
        data.get("teacher_confirmed") is False, "AI label origin must remain explicit"
    )
    segments = data.get("segments", [])
    require(bool(segments), "No reviewed segments")
    last = -math.inf
    for segment in segments:
        start, end = float(segment["start_s"]), float(segment["end_s"])
        require(
            math.isfinite(start) and math.isfinite(end) and 0 <= start < end,
            "Invalid segment bounds",
        )
        require(start >= last, "Reviewed segments overlap or are out of order")
        require(segment["label_id"] in ALLOWED, "Unsupported user-source label")
        last = end


def split_user_rows(
    times: np.ndarray, data: dict[str, Any]
) -> tuple[dict[str, list[dict]], dict]:
    """Split endpoint labels, then remove any shared actual context observations."""
    validate_annotations(data)
    require(
        times.ndim == 1
        and len(times) > 1
        and np.isfinite(times).all()
        and bool((np.diff(times) > 0).all()),
        "Invalid observed times",
    )
    counts = Counter(segment["label_id"] for segment in data["segments"])
    require(
        counts["measure_length"] == 2,
        "Exactly two reviewed measure_length events required",
    )
    require(
        all(counts[label] == 1 for label in ALLOWED - {"measure_length"}),
        "Expected one reviewed event for each remaining supported label",
    )
    rows: dict[str, list[dict]] = {"train": [], "validation": [], "excluded": []}
    occurrences: Counter = Counter()
    intervals = []
    for event, segment in enumerate(data["segments"]):
        label = segment["label_id"]
        start, end = float(segment["start_s"]), float(segment["end_s"])
        occurrences[label] += 1
        if label == "measure_length":
            roles = {"train" if occurrences[label] == 1 else "validation": (start, end)}
        elif label == "release_timing":
            roles = {"train": (start, end)}
        else:
            boundary = start + 0.6 * (end - start)
            require(
                start < boundary - GAP_SIDE_SECONDS < boundary + GAP_SIDE_SECONDS < end,
                f"Segment too short for isolated holdout: {label}",
            )
            roles = {
                "train": (start, boundary - GAP_SIDE_SECONDS),
                "validation": (boundary + GAP_SIDE_SECONDS, end),
            }
        intervals.append({"event_id": event, "label": label, "roles": roles})
        target = -1 if label == "unknown" else ACTION_IDS.index(label)
        for endpoint in np.flatnonzero((times >= start) & (times < end)):
            chosen, startup = choose_context(times, int(endpoint))
            role = next(
                (name for name, (a, b) in roles.items() if a <= times[endpoint] < b),
                "excluded",
            )
            row = {
                "event_id": event,
                "endpoint": int(endpoint),
                "time_s": float(times[endpoint]),
                "label_id": label,
                "target": target,
                "context_indices": chosen.tolist(),
                "context_times_s": times[chosen].tolist(),
                "startup_padding": startup,
            }
            if role == "excluded":
                row["exclusion_reason"] = "3.6-second endpoint separation"
            rows[role].append(row)
    validation_frames = {
        i for row in rows["validation"] for i in row["context_indices"]
    }
    retained = []
    for row in rows["train"]:
        if validation_frames.intersection(row["context_indices"]):
            rows["excluded"].append(
                {
                    **row,
                    "exclusion_reason": "context observation shared with validation",
                }
            )
        else:
            retained.append(row)
    rows["train"] = retained
    training_frames = {i for row in rows["train"] for i in row["context_indices"]}
    require(
        not training_frames.intersection(validation_frames),
        "Training/validation share RGB observations",
    )
    expected_train, expected_validation = ALLOWED, ALLOWED - {"release_timing"}
    require(
        {r["label_id"] for r in rows["train"]} == expected_train,
        "A supported class has no isolated training examples",
    )
    require(
        {r["label_id"] for r in rows["validation"]} == expected_validation,
        "A supported class has no isolated validation examples",
    )
    audit = {
        "interval_roles": intervals,
        "minimum_endpoint_gap_s": 2 * GAP_SIDE_SECONDS,
        "train_validation_shared_frame_indices": [],
        "training_unique_context_frames": len(training_frames),
        "validation_unique_context_frames": len(validation_frames),
        "release_has_validation_support": False,
        "independent_source_test": False,
    }
    for role, values in rows.items():
        audit[role] = {
            "windows": len(values),
            "window_support": dict(Counter(r["label_id"] for r in values)),
            "event_support": {
                label: len({r["event_id"] for r in values if r["label_id"] == label})
                for label in ALLOWED
            },
        }
    return rows, audit


def read_user_features(
    annotations: Path, observed: Path, config: dict
) -> tuple[dict, dict, dict]:
    data = read_json(annotations)
    validate_annotations(data)
    video = Path(data["video"]["path"])
    report = read_json(observed / "observations.json")
    require(
        digest(video) == data["video"]["sha256"] == report["video_sha256"],
        "User video identity mismatch",
    )
    require(
        report["backbone_sha256"] == config["backbone_sha256"]
        and report["encoding"]["batch_frames"] == config["rgb_extraction_batch_frames"]
        and report["encoding"]["video_mean_centering"] is False,
        "User feature extraction protocol mismatch",
    )
    with np.load(observed / "observed-features.npz", allow_pickle=False) as archive:
        features, times, pts = (
            archive["features"],
            archive["times"],
            archive["source_pts_s"],
        )
    require(
        features.dtype == np.float32
        and features.shape == (len(times), 1536)
        and len(times) == report["rgb_observations"]
        and np.isfinite(features).all(),
        "Invalid user features",
    )
    require(
        times.shape == pts.shape
        and np.isfinite(times).all()
        and np.isfinite(pts).all()
        and bool((np.diff(times) > 0).all())
        and bool((np.diff(pts) > 0).all())
        and bool(
            np.allclose(times, pts - report["origin_decoder_pts_s"], atol=1e-7, rtol=0)
        )
        and times[-1] <= report["observed_duration_s"] + 1e-7,
        "Invalid actual feature observation timestamps",
    )
    rows, split_audit = split_user_rows(times, data)
    splits = {}
    for role in ("train", "validation"):
        values = rows[role]
        chosen = np.asarray([r["context_indices"] for r in values], dtype=np.int64)
        splits[role] = {
            "x": features[chosen],
            "y": np.asarray([r["target"] for r in values]),
            "rows": values,
        }
    provenance = {
        "annotations_sha256": digest(annotations),
        "video_sha256": data["video"]["sha256"],
        "features_sha256": digest(observed / "observed-features.npz"),
        "observations_sha256": digest(observed / "observations.json"),
        "feature_binding": "existing decoded feature cache, source/timestamps checked; not independently rebuilt",
    }
    return splits, {"rows": rows, **split_audit}, provenance


def read_public_records(audit: dict, role: str) -> tuple[dict, list[dict]]:
    """Read exact audited RGB windows, without touching object/pose caches."""
    records = [r for r in audit["records"] if r["role"] == role]
    require(bool(records), f"No records for {role}")
    xs, ys, sources, metadata, provenance = [], [], [], [], []
    for record in records:
        cache = Path(record["cache"])
        csv_path = Path(record["frames_directory"]).parent / "action_segments.csv"
        require(
            digest(cache) == record["cache_sha256"],
            f"RGB cache hash mismatch: {record['id']}",
        )
        require(
            digest(csv_path) == record["annotation_sha256"],
            f"Annotation hash mismatch: {record['id']}",
        )
        rgb = np.load(cache, allow_pickle=False)
        require(
            rgb.dtype == np.float32
            and rgb.shape == tuple(record["shape"])
            and rgb.ndim == 2
            and rgb.shape[1] == 1536
            and np.isfinite(rgb).all(),
            f"Invalid public RGB cache: {record['id']}",
        )
        ends, labels, event_ids = [], [], []
        for event_id, segment in enumerate(read_segments(csv_path)):
            points = list(
                range(round(segment.start_s * 10) + 11, round(segment.end_s * 10))
            )
            ends.extend(points)
            labels.extend([segment.label_index] * len(points))
            event_ids.extend([event_id] * len(points))
        keep = np.arange(0, len(labels), record["stride"])
        labels = np.asarray(labels, np.int64)[keep]
        times = np.asarray(ends, dtype=np.float64)[keep] / 10
        require(
            len(labels) == record["windows"],
            f"Public window count differs: {record['id']}",
        )
        chosen, _ = context_indices(times, len(rgb))
        xs.append(rgb[chosen])
        ys.append(labels)
        sources.extend([record["source"]] * len(labels))
        metadata.extend(
            {
                "dataset": record["id"],
                "source": record["source"],
                "event_id": int(event_ids[int(i)]),
                "time_s": float(t),
            }
            for i, t in zip(keep, times, strict=True)
        )
        provenance.append(
            {
                "id": record["id"],
                "source": record["source"],
                "role": role,
                "cache": str(cache),
                "cache_sha256": record["cache_sha256"],
                "annotation": str(csv_path),
                "annotation_sha256": record["annotation_sha256"],
                "windows": len(labels),
                "stride": record["stride"],
            }
        )
    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "sources": np.asarray(sources),
        "rows": metadata,
    }, provenance


def probabilities(model: Candidate, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.to(device).eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model(
                    torch.from_numpy(x[i : i + 128]).to(device),
                    torch.zeros(len(x[i : i + 128]), 285, 12, device=device),
                )
                .exp()
                .cpu()
                for i in range(0, len(x), 128)
            ]
        ).numpy()


def user_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    require(
        y.ndim == 1 and p.shape == (len(y), 6) and len(y) > 0 and np.isfinite(p).all(),
        "Invalid user metric arrays",
    )
    require(bool(((y >= -1) & (y < 6)).all()), "Invalid user target")
    predicted = p.argmax(1)
    ranked = np.sort(p, axis=1)
    accepted = (ranked[:, -1] >= 0.75) & ((ranked[:, -1] - ranked[:, -2]) >= 0.15)
    known, unknown = y >= 0, y < 0
    require(bool(known.any()), "Known user-label support required")
    correct = predicted == y
    per_class = []
    for label in sorted(set(y[known].tolist())):
        support = int((y == label).sum())
        true = int(((y == label) & correct & accepted).sum())
        selected = int((known & accepted & (predicted == label)).sum())
        precision, recall = true / max(1, selected), true / support
        per_class.append(
            {
                "label_id": ACTION_IDS[label],
                "support": support,
                "raw_accuracy": float(correct[y == label].mean()),
                "accepted_correct": true,
                "accepted_precision_known_only": precision,
                "accepted_recall": recall,
                "accepted_f1_known_only": 2
                * precision
                * recall
                / max(1e-12, precision + recall),
            }
        )
    return {
        "windows": len(y),
        "known_windows": int(known.sum()),
        "unknown_windows": int(unknown.sum()),
        "raw_top1_known_accuracy": float(correct[known].mean()),
        "known_accepted_correct": int((known & accepted & correct).sum()),
        "known_accepted_correct_fraction": float((accepted & correct)[known].mean()),
        "accepted_macro_f1_known_only": float(
            np.mean([r["accepted_f1_known_only"] for r in per_class])
        ),
        "known_acceptance_coverage": float(accepted[known].mean()),
        "known_accepted_accuracy": float(correct[known & accepted].mean())
        if (known & accepted).any()
        else None,
        "all_acceptance_coverage": float(accepted.mean()),
        "unknown_false_accepts": int((unknown & accepted).sum()),
        "unknown_false_acceptance_rate": float(accepted[unknown].mean())
        if unknown.any()
        else None,
        "per_class": per_class,
        "unknown_used_for_checkpoint_selection": False,
    }


def selection_key(metric: dict) -> tuple[float, float]:
    return metric["accepted_macro_f1_known_only"], metric[
        "known_accepted_correct_fraction"
    ]


def adaptation_loss(
    logp: torch.Tensor,
    replay_y: torch.Tensor,
    teacher_p: torch.Tensor,
    user_y: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    n = len(replay_y)
    replay, user = logp[:n], logp[n:]
    known, unknown = user_y >= 0, user_y < 0
    supervised = torch.nn.functional.nll_loss(replay, replay_y)
    distillation = torch.nn.functional.kl_div(replay, teacher_p, reduction="batchmean")
    user_known = (
        torch.nn.functional.nll_loss(user[known], user_y[known])
        if known.any()
        else user.sum() * 0
    )
    uniform = -user[unknown].mean() - math.log(6) if unknown.any() else user.sum() * 0
    total = 0.5 * supervised + 0.25 * distillation + user_known + 0.1 * uniform
    require(bool(torch.isfinite(total)), "Nonfinite adaptation loss")
    return total, {
        "replay_nll": float(supervised.detach()),
        "teacher_kl": float(distillation.detach()),
        "user_nll": float(user_known.detach()),
        "unknown_uniform_kl": float(uniform.detach()),
    }


def fit(
    model: Candidate,
    replay: dict,
    teacher: np.ndarray,
    user: dict,
    validation: dict,
    device: torch.device,
    output: Path,
    epochs: int = 30,
) -> tuple[dict, list[dict]]:
    require(epochs > 0, "Positive epochs required")
    model.to(device)
    initial_buffers = {n: p.detach().cpu().clone() for n, p in model.named_buffers()}
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    counts = Counter(zip(replay["sources"].tolist(), replay["y"].tolist(), strict=True))
    weights = torch.tensor(
        [
            1 / math.sqrt(counts[s, int(y)])
            for s, y in zip(replay["sources"], replay["y"], strict=True)
        ],
        dtype=torch.float64,
    )
    user_counts = Counter(user["y"].tolist())
    user_weights = torch.tensor(
        [1 / user_counts[int(y)] for y in user["y"]], dtype=torch.float64
    )
    replay_x = torch.from_numpy(replay["x"]).to(device)
    replay_y = torch.from_numpy(replay["y"]).to(device)
    teacher_p = torch.from_numpy(teacher).to(device)
    user_x, user_y = (
        torch.from_numpy(user["x"]).to(device),
        torch.from_numpy(user["y"]).to(device),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    best_metric = user_metrics(
        validation["y"], probabilities(model, validation["x"], device)
    )
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch, history = 0, [{"epoch": 0, "validation": best_metric}]
    steps = math.ceil(len(replay_y) / 96)
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for _ in range(steps):
            ri = torch.multinomial(
                weights, 96, replacement=True, generator=generator
            ).to(device)
            ui = torch.multinomial(
                user_weights, 32, replacement=True, generator=generator
            ).to(device)
            x = torch.cat((replay_x[ri], user_x[ui]))
            optimizer.zero_grad(set_to_none=True)
            logp = model(x, torch.zeros(len(x), 285, 12, device=device))
            loss, terms = adaptation_loss(logp, replay_y[ri], teacher_p[ri], user_y[ui])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            losses.append({"total": float(loss.detach()), **terms})
        metric = user_metrics(
            validation["y"], probabilities(model, validation["x"], device)
        )
        history.append(
            {
                "epoch": epoch,
                "loss": {k: float(np.mean([r[k] for r in losses])) for k in losses[0]},
                "validation": metric,
            }
        )
        if selection_key(metric) > selection_key(best_metric):
            best_metric, best_epoch = metric, epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if epoch % 5 == 0 or epoch == 1:
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "known_accepted_correct": metric["known_accepted_correct"],
                        "known_raw_accuracy": metric["raw_top1_known_accuracy"],
                        "accepted_macro_f1": metric["accepted_macro_f1_known_only"],
                        "best_epoch": best_epoch,
                    }
                ),
                flush=True,
            )
            write_json(output / "history.json", history)
    model.load_state_dict(best_state, strict=True)
    require(
        all(
            torch.equal(p.detach().cpu(), initial_buffers[n])
            for n, p in model.named_buffers()
        ),
        "Original member normalization changed",
    )
    selected = {
        "epoch": best_epoch,
        "selection_role": "known-source-isolated-time-validation",
        "selection_key": [
            "accepted_macro_f1_known_only",
            "known_accepted_correct_fraction",
        ],
        "validation": best_metric,
        "public_regression_used_for_selection": False,
        "unknown_accuracy_used_for_selection": False,
        "normalization_exactly_preserved": True,
    }
    return selected, history


def write_predictions(
    path: Path, split: dict, baseline: np.ndarray, selected: np.ndarray
) -> None:
    rows = []
    for meta, target, old, new in zip(
        split["rows"], split["y"], baseline, selected, strict=True
    ):
        row = {**meta, "truth": "unknown" if target == -1 else ACTION_IDS[int(target)]}
        for prefix, p in (("baseline", old), ("selected", new)):
            ranked = np.sort(p)
            accepted = bool(ranked[-1] >= 0.75 and ranked[-1] - ranked[-2] >= 0.15)
            row.update(
                {
                    f"{prefix}_raw_label": ACTION_IDS[int(p.argmax())],
                    f"{prefix}_accepted_label": ACTION_IDS[int(p.argmax())]
                    if accepted
                    else "unknown",
                    f"{prefix}_confidence": float(ranked[-1]),
                    f"{prefix}_margin": float(ranked[-1] - ranked[-2]),
                }
            )
        rows.append(
            {
                k: json.dumps(v) if isinstance(v, (list, dict)) else v
                for k, v in row.items()
            }
        )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--observed", type=Path, default=OBSERVED)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-regression", action="store_true")
    args = parser.parse_args()
    require(
        not args.output.exists(),
        "Choose a new run directory; existing work is never overwritten",
    )
    args.output.mkdir(parents=True)
    sources = args.output / "sources"
    sources.mkdir()
    for name in (
        Path(__file__).name,
        "package_pendulum_rgb_candidate.py",
        "predict_pendulum_rgb_video.py",
    ):
        shutil.copyfile(ROOT / "ml" / name, sources / name)
    source_checksums = {p.name: digest(p) for p in sources.iterdir()}
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model, config = load_candidate(args.base)
    require(
        config["arm"] == "rgb"
        and config["action_ids"] == ACTION_IDS
        and len(config["seeds"]) == 5,
        "Expected the existing five-member pure RGB candidate",
    )
    user, split_audit, user_provenance = read_user_features(
        args.annotations, args.observed, config
    )
    write_json(args.output / "user-split-audit.json", split_audit)
    audit = read_json(args.base / "audit.json")
    replay, replay_provenance = read_public_records(
        audit, "training-and-source-cross-validation"
    )
    require(
        len(replay_provenance) == 22 and len(replay["y"]) == 4329,
        "Expected the exact original 22 training records / 4329 replay windows",
    )
    test_sources = {
        r["source"]
        for r in audit["records"]
        if r["role"] != "training-and-source-cross-validation"
    }
    require(
        not set(replay["sources"].tolist()).intersection(test_sources),
        "Public source roles overlap",
    )
    protocol = {
        "scope": "research_known_source_adaptation_only",
        "teacher_confirmed": False,
        "epochs": 30,
        "seed": SEED,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "batch": {"replay": 96, "user": 32},
        "replay_sampling": "inverse sqrt(source,class) count",
        "user_sampling": "equal mass for each supported label including unknown",
        "loss_weights": {
            "replay_nll": 0.5,
            "teacher_kl": 0.25,
            "user_nll": 1.0,
            "unknown_uniform_kl": 0.1,
        },
        "thresholds": {"minimum_confidence": 0.75, "minimum_margin": 0.15},
        "user": user_provenance,
        "base_config_sha256": digest(args.base / "config.json"),
        "base_audit_sha256": digest(args.base / "audit.json"),
        "replay": replay_provenance,
        "source_snapshots": source_checksums,
        "torch": torch.__version__,
        "device": str(device),
        "user_public_source_independence_confirmed": False,
        "automatic_deployment_allowed": False,
    }
    write_json(args.output / "protocol.json", protocol)
    if args.prepare_only:
        print(
            json.dumps(
                {
                    "status": "prepared-only",
                    "user_split": {r: len(s["y"]) for r, s in user.items()},
                    "replay_windows": len(replay["y"]),
                }
            ),
            flush=True,
        )
        return
    baseline_p = {
        role: probabilities(base_model, split["x"], device)
        for role, split in user.items()
    }
    teacher = probabilities(base_model, replay["x"], device)
    np.savez_compressed(
        args.output / "replay-teacher-probabilities.npz", probabilities=teacher
    )
    model = copy.deepcopy(base_model)
    selection, history = fit(
        model, replay, teacher, user["train"], user["validation"], device, args.output
    )
    write_json(args.output / "selection.json", selection)
    write_json(args.output / "history.json", history)
    selected_p = {
        role: probabilities(model, split["x"], device) for role, split in user.items()
    }
    result = {"baseline": {}, "adapted": {}}
    for role, split in user.items():
        result["baseline"][role] = user_metrics(split["y"], baseline_p[role])
        result["adapted"][role] = user_metrics(split["y"], selected_p[role])
        write_predictions(
            args.output / f"user-{role}-predictions.csv",
            split,
            baseline_p[role],
            selected_p[role],
        )
    require(
        selection_key(result["adapted"]["validation"])
        == selection_key(selection["validation"]),
        "Selected state metrics differ from recorded selection",
    )
    candidate = args.output / "candidate"
    candidate.mkdir()
    new_config = {
        **config,
        "scope": "research_known_source_adaptation_only",
        "teacher_confirmed": False,
        "scoring_enabled": False,
        "service_default_changed": False,
        "automatic_deployment_allowed": False,
        "adaptation": selection,
        "source_video_sha256": user_provenance["video_sha256"],
        "normalization": "original run-v2 member means/std retained exactly",
        "known_source_adaptation_only": True,
    }
    validation = user["validation"]
    verification = export_and_verify(
        model,
        candidate,
        new_config,
        [
            {
                "rgb": validation["x"],
                "pose": np.zeros((len(validation["y"]), 285, 12), np.float32),
            }
        ],
    )
    regression = None
    if not args.skip_regression:
        roles = {r["role"] for r in audit["records"]} - {
            "training-and-source-cross-validation"
        }
        require(len(roles) == 1, "Unexpected public regression record roles")
        regression_data, regression_provenance = read_public_records(audit, roles.pop())
        require(
            len(regression_provenance) == 6 and len(regression_data["y"]) == 5635,
            "Expected exact known six-source / 5635-window regression",
        )
        old, new = (
            probabilities(base_model, regression_data["x"], device),
            probabilities(model, regression_data["x"], device),
        )
        regression = {
            "role": "previously examined public-source regression diagnosis, not new classroom test",
            "baseline": public_metrics(regression_data["y"], old),
            "adapted": public_metrics(regression_data["y"], new),
            "provenance": regression_provenance,
            "used_for_checkpoint_selection": False,
        }
        suspect = {"BV16Q7wzTEHB", "BV13HmhBxELP"}
        keep = np.asarray(
            [row["source"] not in suspect for row in regression_data["rows"]]
        )
        require(
            int(keep.sum()) == 3930,
            "Expected exact 3930-window four-source regression subset",
        )
        regression["suspected_repost_sources_excluded"] = sorted(suspect)
        regression["four_source_subset"] = {
            "role": "known regression subset after excluding suspected cross-ID reposts; not proven independent classroom test",
            "baseline": public_metrics(regression_data["y"][keep], old[keep]),
            "adapted": public_metrics(regression_data["y"][keep], new[keep]),
            "used_for_checkpoint_selection": False,
        }
        write_predictions(
            args.output / "public-regression-predictions.csv", regression_data, old, new
        )
    write_json(
        args.output / "report.json",
        {
            "status": "research-known-source-adaptation-completed",
            "user": result,
            "selection": selection,
            "onnx_verification": verification,
            "public_regression": regression,
            "protocol": protocol,
            "teacher_probabilities_sha256": digest(
                args.output / "replay-teacher-probabilities.npz"
            ),
            "limitations": [
                "Known uploaded source only; isolated time holdout shares person/session.",
                "AI weak labels, not teacher-confirmed gold.",
                "Short release is train-only; record has no user support.",
                "Public sources are known regression diagnosis, never used for selection.",
                "No independent classroom, quality-score, or timing synchrony accuracy established.",
            ],
        },
    )
    print(
        json.dumps(
            {
                "baseline_validation": result["baseline"]["validation"],
                "adapted_validation": result["adapted"]["validation"],
                "selected_epoch": selection["epoch"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
