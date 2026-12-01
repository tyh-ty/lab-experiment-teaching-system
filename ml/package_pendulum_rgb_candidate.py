"""Package a causal, reloadable pendulum candidate selected only by training CV.

This does not install a model. Existing RGB caches receive a post-hoc audit,
not a claim that they originally contained source/protocol identity metadata.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from action_benchmark_manifest import load_benchmark_manifest
from evaluate_action_independent_datasets import labelled_windows
from real_lab_training import image_views
from safetensors.torch import load_file, save_file
from torch import nn
from train_pendulum_action_model import LABELS, DatasetSpec, load_dataset_features

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "ml/improve_pendulum_action_model.py"
TRAINING = ROOT / "ml/benchmarks/simple-pendulum-model1-training-v4-round11.json"
BENCHMARK = ROOT / "ml/benchmarks/simple-pendulum-v1.json"
CAUSAL_ARMS = {
    "skeleton": (False, True),
    "rgb": (True, False),
    "rgb_skeleton": (True, True),
}
SEEDS = tuple(20261031 + i for i in range(5))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_source() -> Any:
    spec = importlib.util.spec_from_file_location("pendulum_rgb_experiment", SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_causal(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Do not consume the experiment's test report or centered-arm scores."""
    eligible = []
    for row in rows:
        if row["arm"] not in CAUSAL_ARMS:
            continue
        folds = np.asarray(row["fold_macro_recall"], dtype=float)
        if folds.ndim != 1 or len(folds) < 2 or not np.isfinite(folds).all():
            raise ValueError("Nonempty finite source-fold scores required")
        if not ((folds >= 0) & (folds <= 1)).all():
            raise ValueError("Invalid fold recall")
        if not np.isclose(float(folds.mean()), row["selection"], atol=1e-12, rtol=0):
            raise ValueError("CV selection is not the mean source-fold macro recall")
        eligible.append(row)
    if not eligible:
        raise ValueError("No noncentered causal arm in completed cross validation")
    # Preserve the original CV row order to resolve exact ties deterministically.
    return dict(max(eligible, key=lambda row: row["selection"]))


def context_indices(times: np.ndarray, frames: int) -> tuple[np.ndarray, int]:
    """Floor to observed 5 FPS; only pre-origin history repeats first observation."""
    times = np.asarray(times)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or frames < 1:
        raise ValueError("Finite, nonempty endpoints and RGB cache required")
    if (times < 0).any() or (np.diff(times) < 0).any():
        raise ValueError("Endpoints must be chronological and nonnegative")
    ends = (times * 5).astype(np.int64)
    if (ends >= frames).any():
        raise ValueError("RGB endpoint exceeds observed cache; refusing end clamping")
    chosen = ends[:, None] - 3 * np.arange(5, -1, -1)
    missing_history = chosen < 0
    # This explicit startup padding is causal and preserves the frozen early windows.
    chosen[missing_history] = 0
    if (chosen < 0).any() or (chosen >= frames).any() or (chosen > ends[:, None]).any():
        raise ValueError("Noncausal or out-of-bounds RGB context")
    return chosen, int(missing_history.any(axis=1).sum())


def summarize_numpy(rgb: np.ndarray, pose: np.ndarray, arm: str) -> np.ndarray:
    use_rgb, use_pose = CAUSAL_ARMS[arm]
    parts = []
    if use_rgb:
        parts.extend((rgb.mean(1), rgb[:, -1], rgb[:, -1] - rgb[:, 0]))
    if use_pose:
        parts.extend((pose.mean(2), pose.std(2), pose[:, :, -1] - pose[:, :, 0]))
    return np.concatenate(parts, axis=1).astype(np.float32)


def build_head(width: int, structure: dict[str, Any]) -> nn.Module:
    if not structure["hidden"]:
        return nn.Sequential(nn.Dropout(structure["dropout"]), nn.Linear(width, 6))
    return nn.Sequential(
        nn.Dropout(structure["dropout"]),
        nn.Linear(width, structure["hidden"]),
        nn.GELU(),
        nn.Dropout(structure["dropout"]),
        nn.Linear(structure["hidden"], 6),
    )


class Member(nn.Module):
    def __init__(self, head: nn.Module, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.head = head
        self.register_buffer("mean", torch.from_numpy(mean.copy()).float())
        self.register_buffer("std", torch.from_numpy(std.copy()).float())

    def forward(self, summary: torch.Tensor) -> torch.Tensor:
        return self.head((summary - self.mean) / self.std).softmax(1)


class Candidate(nn.Module):
    """Unstandardized RGB observations and preprocessed 285x12 pose to log-probs."""

    def __init__(self, arm: str, members: list[Member]):
        super().__init__()
        if arm not in CAUSAL_ARMS or not members:
            raise ValueError("A causal arm and at least one member are required")
        self.arm = arm
        self.members = nn.ModuleList(members)

    def forward(self, rgb_features: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        use_rgb, use_pose = CAUSAL_ARMS[self.arm]
        parts = []
        if use_rgb:
            parts.extend(
                (
                    rgb_features.mean(1),
                    rgb_features[:, -1],
                    rgb_features[:, -1] - rgb_features[:, 0],
                )
            )
        if use_pose:
            mean = pose.mean(2)
            # NumPy std uses ddof=0; the explicit population variance exports to ONNX.
            std = ((pose - mean.unsqueeze(2)).square().mean(2)).sqrt()
            parts.extend((mean, std, pose[:, :, -1] - pose[:, :, 0]))
        summary = torch.cat(parts, dim=1)
        probabilities = torch.stack([member(summary) for member in self.members]).mean(
            0
        )
        return probabilities.clamp_min(1e-12).log()


def load_candidate(directory: Path) -> tuple[Candidate, dict[str, Any]]:
    config = read_json(directory / "config.json")
    if digest(directory / "head.safetensors") != config["state_sha256"]:
        raise ValueError("Candidate state checksum mismatch")
    arm = config["arm"]
    width = 4608 * CAUSAL_ARMS[arm][0] + 855 * CAUSAL_ARMS[arm][1]
    members = [
        Member(
            build_head(width, config["structure"]),
            np.zeros(width, np.float32),
            np.ones(width, np.float32),
        )
        for _ in config["seeds"]
    ]
    model = Candidate(arm, members)
    state = load_file(str(directory / "head.safetensors"))
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Nonfinite saved state")
    model.load_state_dict(state, strict=True)
    if any(bool((member.std <= 0).any()) for member in model.members):
        raise ValueError("Nonpositive saved normalization scale")
    return model.eval(), config


def audit_rgb_cache(
    spec: DatasetSpec, cache_dir: Path, output: Path, backbone_hash: str
) -> tuple[np.ndarray, dict]:
    paths = sorted(spec.frames_dir.glob("frame_*.jpg"))
    if not paths or any(
        not p.stem.removeprefix("frame_").isdigit()
        or int(p.stem.removeprefix("frame_")) != i
        for i, p in enumerate(paths)
    ):
        raise ValueError(f"Non-contiguous RGB source frames: {spec.dataset_id}")
    cache_path = cache_dir / f"{spec.dataset_id}.npy"
    rgb = np.load(cache_path, allow_pickle=False)
    if (
        rgb.shape != (len(paths), 1536)
        or rgb.dtype != np.float32
        or not np.isfinite(rgb).all()
    ):
        raise ValueError(f"Invalid RGB cache shape/dtype/values: {spec.dataset_id}")
    manifest = [
        {"name": p.name, "bytes": p.stat().st_size, "sha256": digest(p)} for p in paths
    ]
    manifest_path = output / f"{spec.dataset_id}-frames.json"
    write_json(manifest_path, manifest)
    audit = {
        "cache": str(cache_path),
        "cache_sha256": digest(cache_path),
        "shape": list(rgb.shape),
        "frames_directory": str(spec.frames_dir),
        "frames_manifest": manifest_path.name,
        "frames_manifest_sha256": digest(manifest_path),
        "backbone_sha256": backbone_hash,
        "image_views_code_sha256": hashlib.sha256(
            inspect.getsource(image_views).encode()
        ).hexdigest(),
        "audit_type": "post-hoc-source-binding; original cache had no identity metadata",
        "extractor_claim": "frozen ViT-small; padded-full plus center image_views; fp16 CUDA autocast in original extraction",
        "independently_rebuilt_cache": False,
    }
    return rgb, audit


def load_video(
    spec: DatasetSpec,
    stride: int,
    arm: str,
    cache_dir: Path,
    audit_dir: Path,
    backbone_hash: str,
) -> tuple[dict, dict]:
    objects = spec.dataset_dir / "action_object_features_5fps.npz"
    if not objects.is_file():
        raise FileNotFoundError(
            f"Missing existing object cache; refusing implicit dataset mutation: {objects}"
        )
    with np.load(objects, allow_pickle=False) as archive:
        values = archive["features"]
    if (
        values.ndim != 2
        or values.shape[1] != 25
        or not len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid object cache: {objects}")
    rgb, audit = audit_rgb_cache(spec, cache_dir, audit_dir, backbone_hash)
    if len(values) != len(rgb):
        raise ValueError(f"Object/RGB observation counts disagree: {spec.dataset_id}")
    features, segments = load_dataset_features(
        spec,
        ROOT / "backend/models/actions/mechanics/detector.onnx",
        ROOT / "backend/models/actions/mechanics/detector-config.json",
        False,
        feature_schema="pendulum-person-pose-hand-hybrid-v3",
        label_mode="legacy",
    )
    windows, labels, metadata = labelled_windows(features, segments, 12)
    keep = np.arange(0, len(labels), stride)
    windows, labels = windows[keep], labels[keep]
    metadata = [metadata[i] for i in keep]
    times = np.asarray([row["timestamp_s"] for row in metadata])
    chosen, padded = context_indices(times, len(rgb))
    context = rgb[chosen]
    if not np.isfinite(windows).all():
        raise ValueError(f"Nonfinite skeleton windows: {spec.dataset_id}")
    audit.update(
        {
            "id": spec.dataset_id,
            "source": spec.dataset_dir.name.split("-")[0],
            "annotation_sha256": digest(spec.segments_csv),
            "object_cache_sha256": digest(objects),
            "pose_csv_sha256": digest(spec.media_dir / "mediapipe_pose_full33.csv"),
            "hands_csv_sha256": digest(spec.media_dir / "skeleton_hands42.csv"),
            "windows": len(labels),
            "stride": stride,
            "startup_padded_windows": padded,
        }
    )
    return {
        "id": spec.dataset_id,
        "source": audit["source"],
        "pose": windows,
        "rgb": context,
        "summary": summarize_numpy(context, windows, arm),
        "labels": labels,
        "metadata": metadata,
        "times": times,
    }, audit


def prepare_specs(legacy: Any) -> tuple[list[DatasetSpec], list[DatasetSpec], dict]:
    manifest = load_benchmark_manifest(BENCHMARK, ROOT)
    test = [
        item.to_dataset_spec()
        for item in manifest.datasets_for("model1", "independent-test")
    ]
    sources = {spec.dataset_dir.name.split("-")[0] for spec in test}
    training = read_json(TRAINING)
    train = legacy.training_specs(sources)
    expected = {
        str((ROOT / row["directory"]).resolve()): row
        for row in training["builtInDatasets"] + training["extraDatasets"]
    }
    if not train or {spec.dataset_dir.name.split("-")[0] for spec in train} & sources:
        raise ValueError("Empty training set or source overlap with frozen test")
    for spec in train:
        declaration = expected[str(spec.dataset_dir.resolve())]
        if digest(spec.segments_csv) != declaration["annotationSha256"]:
            raise ValueError(f"Training annotation hash mismatch: {spec.dataset_id}")
    included = {str(spec.dataset_dir.resolve()) for spec in train}
    return (
        train,
        test,
        {
            "benchmark_sha256": digest(BENCHMARK),
            "training_manifest_sha256": digest(TRAINING),
            "train_source_ids": sorted(
                {s.dataset_dir.name.split("-")[0] for s in train}
            ),
            "test_source_ids": sorted(sources),
            "training_test_source_overlap": [],
            "original_development_sources_included_in_cv": [
                row["directory"]
                for row in training["extraDatasets"]
                if row["role"] == "validation"
                and str((ROOT / row["directory"]).resolve()) in included
            ],
            "manifest_entries_not_used": [
                row["directory"] for key, row in expected.items() if key not in included
            ],
        },
    )


def probabilities(model: Candidate, video: dict, device: torch.device) -> np.ndarray:
    model.to(device).eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(video["labels"]), 128):
            scores = model(
                torch.from_numpy(video["rgb"][start : start + 128]).to(device),
                torch.from_numpy(video["pose"][start : start + 128]).to(device),
            )
            chunks.append(scores.exp().cpu().numpy())
    return np.concatenate(chunks)


def metrics(y: np.ndarray, probabilities_: np.ndarray) -> dict:
    prediction = probabilities_.argmax(1)
    order = np.sort(probabilities_, axis=1)
    accepted = (order[:, -1] >= 0.75) & (order[:, -1] - order[:, -2] >= 0.15)
    correct = prediction == y
    matrix = np.zeros((6, 6), np.int64)
    np.add.at(matrix, (y, prediction), 1)
    per_class = []
    for i, label in enumerate(LABELS):
        support, count, true = (
            int(matrix[i].sum()),
            int(matrix[:, i].sum()),
            int(matrix[i, i]),
        )
        per_class.append(
            {
                "label": label,
                "support": support,
                "recall": true / support if support else None,
                "precision": true / count if count else None,
            }
        )
    recalls = [row["recall"] for row in per_class if row["support"]]
    return {
        "windows": len(y),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "macro_recall_supported_classes": float(np.mean(recalls)),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "acceptance": {
            "minimum_confidence": 0.75,
            "minimum_margin": 0.15,
            "accepted_windows": int(accepted.sum()),
            "coverage": float(accepted.mean()),
            "accepted_accuracy": float(correct[accepted].mean())
            if accepted.any()
            else None,
            "note": "Reference thresholds only; excludes segment assembly, quality scoring and visibility gates",
        },
    }


def read_baseline(directory: Path) -> tuple[dict, list[dict], dict]:
    report_path, timeline_path = (
        directory / "independent-report.json",
        directory / "independent-timeline.csv",
    )
    report = read_json(report_path)
    if len(report["models"]) != 1 or report["labels"] != list(LABELS):
        raise ValueError("Expected one semantic six-action baseline")
    model = report["models"][0]
    if model["sha256"] != digest(ROOT / "backend/models/actions/mechanics/action.onnx"):
        raise ValueError("Measured baseline no longer matches the installed model")
    with timeline_path.open(encoding="utf-8-sig", newline="") as stream:
        timeline = [
            row for row in csv.DictReader(stream) if row["model"] == model["name"]
        ]
    if len(timeline) != model["overall"]["windows"]:
        raise ValueError("Baseline timeline/report window counts disagree")
    return (
        report,
        timeline,
        {
            "report_sha256": digest(report_path),
            "timeline_sha256": digest(timeline_path),
        },
    )


def check_baseline_alignment(
    videos: list[dict], report: dict, timeline: list[dict]
) -> None:
    actual = []
    for video in videos:
        actual.extend(
            (
                video["id"],
                row["segment_index"],
                float(row["timestamp_s"]),
                LABELS[int(y)],
            )
            for row, y in zip(video["metadata"], video["labels"], strict=True)
        )
    expected = [
        (
            row["dataset"],
            int(row["segment_index"]),
            float(row["timestamp_s"]),
            row["expected"],
        )
        for row in timeline
    ]
    if actual != expected or len(actual) != report["models"][0]["overall"]["windows"]:
        raise ValueError(
            "Candidate does not use the baseline's exact annotated windows/order"
        )


def export_and_verify(
    model: Candidate, output: Path, config: dict, tests: list[dict]
) -> dict:
    model.cpu().eval()
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()},
        str(output / "head.safetensors"),
    )
    config["state_sha256"] = digest(output / "head.safetensors")
    write_json(output / "config.json", config)
    reloaded, _ = load_candidate(output)
    first = tests[0]
    torch.onnx.export(
        reloaded,
        (torch.from_numpy(first["rgb"][:1]), torch.from_numpy(first["pose"][:1])),
        str(output / "head.onnx"),
        input_names=["rgb_features", "pose"],
        output_names=["log_probabilities"],
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(output / "head.onnx"), options, providers=["CPUExecutionProvider"]
    )
    input_names = {item.name for item in session.get_inputs()}
    rgb = np.concatenate([v["rgb"] for v in tests])
    pose = np.concatenate([v["pose"] for v in tests])
    indices = np.linspace(0, len(rgb) - 1, min(32, len(rgb)), dtype=int)
    errors, reload_errors = [], []
    for i in indices:
        values = {"rgb_features": rgb[i : i + 1], "pose": pose[i : i + 1]}
        with torch.inference_mode():
            expected = model(
                torch.from_numpy(values["rgb_features"]),
                torch.from_numpy(values["pose"]),
            ).numpy()
            observed = reloaded(
                torch.from_numpy(values["rgb_features"]),
                torch.from_numpy(values["pose"]),
            ).numpy()
        np.testing.assert_array_equal(expected, observed)
        onnx = session.run(
            None, {name: value for name, value in values.items() if name in input_names}
        )[0]
        np.testing.assert_allclose(onnx, expected, atol=3e-4, rtol=3e-4)
        errors.append(float(np.abs(onnx - expected).max()))
        reload_errors.append(float(np.abs(observed - expected).max()))
    config["onnx_sha256"] = digest(output / "head.onnx")
    config["onnx_inputs"] = [
        {"name": v.name, "shape": v.shape, "dtype": v.type}
        for v in session.get_inputs()
    ]
    write_json(output / "config.json", config)
    return {
        "real_windows": len(indices),
        "reload_max_abs_error": max(reload_errors),
        "onnx_max_abs_error": max(errors),
    }


def evaluate(
    model: Candidate,
    tests: list[dict],
    baseline_report: dict,
    timeline: list[dict],
    device: torch.device,
    output: Path,
) -> dict:
    check_baseline_alignment(tests, baseline_report, timeline)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    baseline = ort.InferenceSession(
        str(ROOT / "backend/models/actions/mechanics/action.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )
    results, labels, new_chunks, old_chunks, rows = [], [], [], [], []
    offset = 0
    for video in tests:
        old_scores = np.concatenate(
            [
                baseline.run(None, {baseline.get_inputs()[0].name: x[None]})[0]
                for x in video["pose"]
            ]
        )
        old_p = np.exp(old_scores - old_scores.max(1, keepdims=True))
        old_p /= old_p.sum(1, keepdims=True)
        new_p = probabilities(model, video, device)
        for meta, y, old, new, reference in zip(
            video["metadata"],
            video["labels"],
            old_p,
            new_p,
            timeline[offset : offset + len(new_p)],
            strict=True,
        ):
            if LABELS[int(old.argmax())] != reference["predicted"] or not np.isclose(
                old.max(), float(reference["confidence"]), atol=6e-7, rtol=0
            ):
                raise ValueError(
                    "Reloaded installed baseline differs from measured baseline timeline"
                )
            row = {
                "dataset": video["id"],
                "source": video["source"],
                "segment_index": meta["segment_index"],
                "time_s": meta["timestamp_s"],
                "truth": LABELS[int(y)],
            }
            for prefix, p in (("baseline", old), ("candidate", new)):
                ranked = np.sort(p)
                row.update(
                    {
                        f"{prefix}_prediction": LABELS[int(p.argmax())],
                        f"{prefix}_confidence": float(ranked[-1]),
                        f"{prefix}_margin": float(ranked[-1] - ranked[-2]),
                        f"{prefix}_accepted": bool(
                            ranked[-1] >= 0.75 and ranked[-1] - ranked[-2] >= 0.15
                        ),
                    }
                )
            rows.append(row)
        results.append(
            {
                "dataset": video["id"],
                "source": video["source"],
                "baseline": metrics(video["labels"], old_p),
                "candidate": metrics(video["labels"], new_p),
            }
        )
        offset += len(new_p)
        labels.append(video["labels"])
        old_chunks.append(old_p)
        new_chunks.append(new_p)
    with (output / "predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    y = np.concatenate(labels)
    return {
        "baseline": metrics(y, np.concatenate(old_chunks)),
        "candidate": metrics(y, np.concatenate(new_chunks)),
        "per_source": results,
        "baseline_reported_metrics": baseline_report["models"][0]["overall"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output/teaching-actions-20261031/pendulum-candidate",
    )
    parser.add_argument(
        "--experiment", type=Path, default=ROOT / "output/pendulum-improve-20261031"
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "output/teaching-actions-20261031/pendulum-baseline",
    )
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Explicitly allow fitting the five selected seed members",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if not args.fit:
        parser.error("Pass --fit only after the original GPU experiment has finished")
    if args.output.exists():
        raise FileExistsError(
            "Use a new output directory; existing candidates are never overwritten"
        )
    cv_path = args.experiment / "cross-validation.json"
    selection = select_causal(read_json(cv_path))
    args.output.mkdir(parents=True)
    audit_dir = args.output / "audit"
    audit_dir.mkdir()
    snapshots = args.output / "source"
    snapshots.mkdir()
    source_hash = digest(SOURCE)
    for path in (
        SOURCE,
        Path(__file__),
        ROOT / "ml/real_lab_training.py",
        ROOT / "ml/lab_operation_image_probe.py",
        ROOT / "ml/train_pendulum_action_model.py",
        ROOT / "ml/action_benchmark_manifest.py",
    ):
        shutil.copyfile(path, snapshots / path.name)
    write_json(
        args.output / "selection.json",
        {
            "criterion": "max mean source-fold macro recall; causal arms only",
            "selected": selection,
            "cv_sha256": digest(cv_path),
            "test_metrics_used": False,
        },
    )
    legacy = load_source()
    train_specs, test_specs, provenance = prepare_specs(legacy)
    provenance.update(
        {
            "legacy_source_sha256": source_hash,
            "cv_sha256": digest(cv_path),
            "snapshots": {p.name: digest(p) for p in snapshots.iterdir()},
        }
    )
    backbone_hash = digest(legacy.BACKBONE)
    torch.set_num_threads(4)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    train, records = [], []
    for spec in train_specs:
        video, record = load_video(
            spec,
            5,
            selection["arm"],
            args.experiment / "rgb-features",
            audit_dir,
            backbone_hash,
        )
        record["role"] = "training-and-source-cross-validation"
        train.append(video)
        records.append(record)
        print("audited training", spec.dataset_id, len(video["labels"]), flush=True)
    x, y = (
        np.concatenate([v["summary"] for v in train]),
        np.concatenate([v["labels"] for v in train]),
    )
    sources = np.concatenate([np.full(len(v["labels"]), v["source"]) for v in train])
    structure = {k: selection[k] for k in ("hidden", "dropout", "weight_decay")}
    members = []
    for seed in SEEDS:
        if digest(SOURCE) != source_hash:
            raise ValueError(
                "Original training source changed during candidate packaging"
            )
        head, mean, std = legacy.fit(x, y, sources, structure, device, seed)
        members.append(Member(head.cpu(), mean, std))
        print("fitted seed", seed, flush=True)
    model = Candidate(selection["arm"], members).eval()
    tests = []
    for spec in test_specs:
        video, record = load_video(
            spec,
            1,
            selection["arm"],
            args.experiment / "rgb-features",
            audit_dir,
            backbone_hash,
        )
        record["role"] = "frozen-known-public-video-test"
        tests.append(video)
        records.append(record)
    baseline_report, timeline, baseline_provenance = read_baseline(args.baseline)
    check_baseline_alignment(tests, baseline_report, timeline)
    config = {
        "family": "causal-pendulum-rgb-skeleton-ensemble",
        "arm": selection["arm"],
        "labels": list(LABELS),
        "action_ids": [
            "prepare",
            "measure_length",
            "measure_diameter",
            "release_timing",
            "observe_timing",
            "record",
        ],
        "structure": structure,
        "seeds": list(SEEDS),
        "input_contract": {"rgb_features": [1, 6, 1536], "pose": [1, 285, 12]},
        "output": "log of mean member probabilities; exponentiate or softmax once",
        "backbone_sha256": backbone_hash,
        "feature_schema": "pendulum-person-pose-hand-hybrid-v3",
        "rgb_context": "5FPS floor, offsets [15,12,9,6,3,0]; pre-origin repeats first observed frame; late overflow raises",
        "image_views": "padded full + center crop; CLS+patch-mean per view; 1536D total",
        "image_views_code_sha256": hashlib.sha256(
            inspect.getsource(image_views).encode()
        ).hexdigest(),
        "rgb_extraction_batch_frames": 32,
        "causality_scope": "RGB-only winner; the unused legacy pose path rounds 5FPS objects and may look ahead 0.1s",
        "training_context_may_cross_action_boundary": True,
        "normalization": "train-only summary means/std; embedded in head.onnx",
        "confidence_calibrated": False,
        "scoring_enabled": False,
        "service_default_changed": False,
    }
    verification = export_and_verify(model, args.output, config, tests)
    evaluation = evaluate(model, tests, baseline_report, timeline, device, args.output)
    write_json(
        args.output / "audit.json",
        {"provenance": provenance, "baseline": baseline_provenance, "records": records},
    )
    report = {
        "selection": selection,
        "verification": verification,
        **evaluation,
        "train_windows": len(y),
        "test_windows": len(timeline),
        "training_source_hash": source_hash,
        "test_used_for_selection": False,
        "source_data_audit": "audit.json",
        "torch": torch.__version__,
        "device": str(device),
        "limitations": [
            "Known, reused public-video benchmark, not a new classroom test or scoring accuracy.",
            "Original development sources are intentionally included in training source-fold CV.",
            "Original cache had no identity metadata; current source binding is post-hoc, not an independently rebuilt feature proof.",
            "Threshold coverage excludes visibility gates, segment assembly and operation-quality evaluation.",
        ],
    }
    write_json(args.output / "report.json", report)
    (args.output / "README.md").write_text(
        "# Experimental causal pendulum candidate\n\n"
        "Six semantic pendulum actions, selected from noncentered source-CV arms only. No installation was performed.\n"
        "Use config.json onnx_inputs for actual ONNX inputs: unused inputs may be removed during export.\n"
        "RGB features are six chronological observed vectors, each 1536D, from the frozen ViT image_views protocol. "
        "Pose is the original preprocessed 285x12 feature tensor. All train-summary normalization is embedded.\n"
        "load_candidate() in the project ml/package_pendulum_rgb_candidate.py reloads head.safetensors.\n"
        "See report.json, predictions.csv and audit.json. The original RGB cache lacked provenance metadata; "
        "this run binds its checksum to current source pixel manifests post hoc.\n"
        "These results do not measure operation quality, automatic-score agreement or a new classroom population.\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "arm": selection["arm"],
                "baseline": evaluation["baseline"]["accuracy"],
                "candidate": evaluation["candidate"]["accuracy"],
                "report": str(args.output / "report.json"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
