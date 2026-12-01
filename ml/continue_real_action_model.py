"""Continue the project's installed 285-feature, 12-frame action network.

No RGB/Vision Transformer backbone is used. The original motion and temporal
branches, first classifier layer, and normalization are inherited strictly.
Only the final semantic output layer is replaced for the new action vocabulary.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from real_lab_training import (
    assign_roles,
    decode_candidate_segments,
    digest,
    load_annotations,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
BASE_SHA256 = "5c5ff32c70cc0a5cd71af283c3b7dd75478db58c0a2429ac4dbc53a6f9674a3c"
BASE_ONNX_SHA256 = "a5d88edecd7843ec977e039dfa374b8d0f2725502f1f2e63ff9e91f36a6d8355"
DETECTOR_SHA256 = "81fcfb4dc20c1a6baaf1e005126fb2aef4234ab4a865cf700d5fcba59e0ab315"
PROTOCOL = "project-action285-hybrid-v3:12x10fps:causal-object-hold:stride5"


def inherit_action_model(
    state: dict[str, Any], class_count: int, seed: int = 20261026
) -> Any:
    """Strictly load the original complete model before replacing its last layer."""
    import torch
    from train_pendulum_action_model import TemporalActionNet

    torch.manual_seed(seed)
    model = TemporalActionNet(
        state["feature_mean"].numpy().copy(),
        state["feature_std"].numpy().copy(),
        state["classifier.3.weight"].shape[0],
        use_motion_branch=True,
    )
    model.load_state_dict(state, strict=True)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, class_count)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("classifier."))
    return model.eval()


def frozen_state_equal(model: Any, original: dict[str, Any]) -> bool:
    """Check exact equality of both frozen branches AND original normalization."""
    import torch

    return all(
        torch.equal(value.cpu(), original[name].cpu())
        for name, value in model.state_dict().items()
        if not name.startswith("classifier.")
    )


def action_windows(
    raw: np.ndarray, times: np.ndarray, segment: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Keep every 12-frame input inside one guarded annotated episode."""
    if (
        raw.ndim != 2
        or raw.shape != (len(times), 285)
        or not np.isfinite(raw).all()
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError(
            "Aligned finite 285-feature frames and increasing times required"
        )
    start = int(np.searchsorted(times, segment["start_s"] + 1))
    stop = int(np.searchsorted(times, segment["end_s"] - 1))
    ends = [
        i
        for i in range(start + 11, stop, 5)
        if (np.diff(times[i - 11 : i + 1]) <= 0.15).all()
        and (np.diff(times[i - 11 : i + 1]) >= 0.05).all()
    ]
    return (
        np.stack([raw[i - 11 : i + 1].T for i in ends]).astype(np.float32)
        if ends
        else np.empty((0, 285, 12), np.float32),
        times[ends],
    )


def perception_mask(windows: np.ndarray) -> np.ndarray:
    """Abstain when there is no observable pose, hand, or equipment evidence."""
    pose = (windows[:, 3:132:4, :] >= 0.5).sum(1) >= 4
    hands = windows[:, 258:260, :].max(1) > 0.5
    objects = windows[:, 260::5, :].max(1) >= 0.2
    return (pose | hands | objects).mean(1) >= 0.25


def session(model_path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def object_frame(
    image: np.ndarray, detector: Any, config: dict[str, Any]
) -> np.ndarray:
    """Use the project's exact five equipment channels and legacy YOLO decoding."""
    import cv2
    from train_pendulum_action_model import (
        ACTION_OBJECT_LABELS,
        geometry_passes,
        intersection_over_union,
    )

    height, width = image.shape[:2]
    scale = min(640 / width, 640 / height)
    rw, rh = round(width * scale), round(height * scale)
    px, py = (640 - rw) // 2, (640 - rh) // 2
    canvas = np.full((640, 640, 3), config["input"]["padValue"], np.uint8)
    canvas[py : py + rh, px : px + rw] = cv2.resize(image, (rw, rh))
    tensor = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None] / 255
    result = detector.run(None, {detector.get_inputs()[0].name: tensor})[0][0]
    classes = config["classes"]
    if len(classes) != len(result) - 4:
        raise ValueError("Equipment detector/config channels do not match")
    indices = result[4:].argmax(0)
    scores = result[4:].max(0)
    thresholds = np.array(
        [
            max(config["defaultConfidenceThreshold"], c.get("minimumConfidence", 0))
            for c in classes
        ]
    )
    candidates = []
    for index in np.flatnonzero(scores >= thresholds[indices]):
        kind, score = int(indices[index]), float(scores[index])
        x, y, w, h = result[:4, index]
        box = np.clip(
            np.array(
                [
                    (x - w / 2 - px) / scale / width,
                    (y - h / 2 - py) / scale / height,
                    (x + w / 2 - px) / scale / width,
                    (y + h / 2 - py) / scale / height,
                ],
                np.float32,
            ),
            0,
            1,
        )
        if geometry_passes(classes[kind], box):
            candidates.append((score, kind, box))
    kept = []
    for candidate in sorted(candidates, reverse=True, key=lambda row: row[0]):
        if not any(
            candidate[1] == row[1]
            and intersection_over_union(candidate[2], row[2])
            > config["nms"]["iouThreshold"]
            for row in kept
        ):
            kept.append(candidate)
    features = np.zeros(25, np.float32)
    for score, kind, box in kept:
        label = classes[kind]["prompt"]
        if label not in ACTION_OBJECT_LABELS:
            continue
        offset = ACTION_OBJECT_LABELS.index(label) * 5
        if score > features[offset]:
            features[offset : offset + 5] = (
                score,
                (box[0] + box[2]) / 2,
                (box[1] + box[3]) / 2,
                box[2] - box[0],
                box[3] - box[1],
            )
    return features


def frame_manifest_hash(frames: list[Path]) -> str:
    """Bind every numbered RGB frame, including unsampled populated detections."""
    hasher = hashlib.sha256()
    for path in frames:
        hasher.update(path.name.encode())
        hasher.update(digest(path).encode())
    return hasher.hexdigest()


def equipment_features(
    folder: Path, detector: Any, config: dict[str, Any], destination: Path
) -> tuple[np.ndarray, str]:
    """Reuse only content-verified caches; metadata-free legacy inputs are ignored."""
    import cv2

    frames = sorted((folder / "frames_5fps").glob("frame_*.jpg"))
    if not frames or any(
        path.stem != f"frame_{i:06d}" for i, path in enumerate(frames)
    ):
        raise ValueError(f"Missing/irregular 5 FPS frames: {folder}")
    identity = {
        "frame_manifest_sha256": frame_manifest_hash(frames),
        "detector_sha256": DETECTOR_SHA256,
        "config_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest(),
        "decoder_protocol": "original-five-equipment-channels-v1",
    }
    metadata = destination.with_suffix(".json")
    if destination.exists() and metadata.exists():
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record["identity"] == identity:
            if digest(destination) != record["cache_sha256"]:
                raise ValueError("Equipment cache checksum mismatch")
            with np.load(destination, allow_pickle=False) as saved:
                result = saved["features"]
            if result.shape != (len(frames), 25) or not np.isfinite(result).all():
                raise ValueError("Invalid verified equipment cache")
            return result, record["cache_sha256"]
    rows = []
    for index, path in enumerate(frames):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable equipment frame: {path}")
        rows.append(object_frame(image, detector, config))
        if (index + 1) % 500 == 0:
            print(f"  equipment {folder.name}: {index + 1}/{len(frames)}", flush=True)
    result = np.stack(rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, features=result)
    checksum = digest(destination)
    write_json(metadata, {"identity": identity, "cache_sha256": checksum})
    return result, checksum


def load_project_features(
    video: dict[str, Any],
    source: Path,
    output: Path,
    detector: Any,
    detector_config: dict[str, Any],
) -> dict[str, Any]:
    """Reuse the project's pose/hand encoders and v3 hybrid feature schema."""
    from train_pendulum_action_model import (
        FEATURE_SCHEMA_V3,
        apply_feature_schema,
        read_hand_features,
        read_pose_features,
    )

    folder = (
        ROOT
        / "datasets"
        / ("alum" if video["id"].startswith("alum-") else "project-action-20261026")
        / video["id"]
    )
    pose_path = folder / "mediapipe_action_lite_hands/mediapipe_pose_full33.csv"
    hand_path = folder / "mediapipe_action_lite_hands/skeleton_hands42.csv"
    objects, provenance = equipment_features(
        folder, detector, detector_config, output / f"{video['id']}-objects.npz"
    )
    object_metadata = json.loads(
        (output / f"{video['id']}-objects.json").read_text(encoding="utf-8")
    )
    identity = {
        "source": digest(source / video["filename"]),
        "pose": digest(pose_path),
        "hands": digest(hand_path),
        "rgb_frame_manifest": object_metadata["identity"]["frame_manifest_sha256"],
        "equipment_cache_sha256": provenance,
        "detector": DETECTOR_SHA256,
        "detector_config": digest(
            ROOT
            / "projects_backup_20260907/public/models/lab-yolo/detector-legacy-config.json"
        ),
        "protocol": PROTOCOL,
    }
    cached, metadata = output / f"{video['id']}.npz", output / f"{video['id']}.json"
    if cached.exists() and metadata.exists():
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if record["identity"] == identity:
            with np.load(cached, allow_pickle=False) as saved:
                raw, times = saved["features"], saved["times"]
            if (
                raw.shape != (len(times), 285)
                or not np.isfinite(raw).all()
                or (np.diff(times) <= 0).any()
            ):
                raise ValueError("Invalid project action cache")
            return {**record, "features": raw, "times": times}
    time_map = {}
    with pose_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["landmark_id"]) == 0:
                time_map[int(row["frame_index"])] = float(row["timestamp_ms"]) / 1000
    if not time_map or set(time_map) != set(range(len(time_map))):
        raise ValueError("Pose samples must retain every original frame index")
    times = np.array([time_map[i] for i in range(len(time_map))])
    pose = read_pose_features(pose_path, len(times))
    hands = read_hand_features(hand_path, len(times), pose)
    raw = np.zeros((len(times), 285), np.float32)
    raw[:, :132], raw[:, 132:260] = pose, hands
    # Object observations are held from the past; nearest-neighbour rounding may use future frames.
    object_indices = np.minimum(np.arange(len(times)) // 2, len(objects) - 1)
    raw[:, 260:] = objects[object_indices]
    raw = apply_feature_schema(raw, FEATURE_SCHEMA_V3)
    record = {
        "identity": identity,
        "equipment_cache_provenance": provenance,
        "samples": len(times),
        "cache": str(cached),
        "last_observed_time_s": float(times[-1]),
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cached, features=raw, times=times)
    write_json(metadata, record)
    return {**record, "features": raw, "times": times}


def arrays(data: dict[str, Any], records: dict[str, Any]) -> dict[str, Any]:
    roles = assign_roles(data)
    label_ids = {row["id"]: i for i, row in enumerate(data["labels"])}
    result = {
        role: {"x": [], "y": [], "rows": []}
        for role in ("train", "validation", "diagnostic")
    }
    audit = []
    for row in data["segments"]:
        record = records[row["video_id"]]
        if row["end_s"] > record["times"][-1] + 0.15:
            raise ValueError(f"Annotation exceeds observed video: {row['id']}")
        x, times = action_windows(record["features"], record["times"], row)
        role = roles[row["id"]]
        audit.append({**row, "role": role, "windows": len(x)})
        if len(x):
            result[role]["x"].append(x)
            result[role]["y"].extend([label_ids[row["label"]]] * len(x))
            result[role]["rows"].extend(
                {
                    "video_id": row["video_id"],
                    "segment_id": row["id"],
                    "time_s": float(t),
                }
                for t in times
            )
    for split in result.values():
        split["x"] = (
            np.concatenate(split["x"])
            if split["x"]
            else np.empty((0, 285, 12), np.float32)
        )
        split["y"] = np.asarray(split["y"], dtype=np.int64)
    result["audit"] = audit
    return result


def embeddings(model: Any, x: np.ndarray, device: Any) -> Any:
    import torch

    model.eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model.encode_features(torch.from_numpy(x[i : i + 256]).to(device))
                .clone()
                .cpu()
                for i in range(0, len(x), 256)
            ]
        )


def probabilities(model: Any, x: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    if not len(x):
        return np.empty((0, model.classifier[-1].out_features), np.float32)
    with torch.inference_mode():
        return torch.cat(
            [
                model(torch.from_numpy(x[i : i + 256])).softmax(1)
                for i in range(0, len(x), 256)
            ]
        ).numpy()


def train_classifier(
    model: Any, splits: dict[str, Any], epochs: int, seed: int
) -> dict[str, Any]:
    import torch
    from vla_probe_model import classification_metrics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train = embeddings(model, splits["train"]["x"], device).to(device)
    valid = embeddings(model, splits["validation"]["x"], device).to(device)
    # Encoding remains frozen and dropout disabled; only inherited classifier layers are trained.
    train = train.clone()
    valid = valid.clone()
    targets = torch.from_numpy(splits["train"]["y"]).to(device)
    counts = np.bincount(
        splits["train"]["y"], minlength=model.classifier[-1].out_features
    )
    weights = np.where(
        counts > 0, counts.sum() / (len(counts) * np.maximum(counts, 1)), 0
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(), lr=2e-4, weight_decay=0.01
    )
    generator = torch.Generator().manual_seed(seed)
    history, best, best_state, best_epoch = [], -1.0, None, 0
    for epoch in range(epochs):
        model.classifier.train()
        losses = []
        for indices in torch.randperm(len(train), generator=generator).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(
                model.classifier(train[indices.to(device)]), targets[indices.to(device)]
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.classifier.eval()
        with torch.no_grad():
            predicted = model.classifier(valid).argmax(1).cpu().numpy()
        metric = classification_metrics(
            splits["validation"]["y"], predicted, class_count=len(counts)
        )
        score = metric["macro_f1_all_classes"]
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(losses)),
                "validation_macro_f1": score,
            }
        )
        if score > best:
            best, best_state, best_epoch = (
                score,
                copy.deepcopy(model.classifier.state_dict()),
                epoch + 1,
            )
        if (epoch + 1) % 10 == 0:
            print(
                f"epoch {epoch + 1}/{epochs}, validation macro-F1 {score:.3f}",
                flush=True,
            )
    model.classifier.load_state_dict(best_state)
    model.cpu().eval()
    return {
        "epochs": history,
        "best_epoch": best_epoch,
        "selection_split": "within-session-validation",
        "seed": seed,
        "learning_rate": 2e-4,
    }


def emit_timelines(
    model: Any, data: dict[str, Any], records: dict[str, Any], output: Path
) -> None:
    for video in data["videos"]:
        raw, times = records[video["id"]]["features"], records[video["id"]]["times"]
        ends = list(range(11, len(raw), 5))
        x = np.stack([raw[i - 11 : i + 1].T for i in ends]).astype(np.float32)
        probs = probabilities(model, x)
        evidence = perception_mask(x)
        decoding = probs.copy()
        # Equal probabilities cause unknown, retaining raw probabilities in the audit CSV.
        decoding[~evidence] = 1 / len(data["labels"])
        candidates, segments = decode_candidate_segments(
            times[ends], decoding, data["labels"]
        )
        path = output / "timelines" / video["id"]
        path.mkdir(parents=True, exist_ok=True)
        write_json(
            path / "timeline.json",
            {
                "model_family": "existing-project-TemporalActionNet",
                "protocol": PROTOCOL,
                "scoring_enabled": False,
                "source_role": "known-diagnostic"
                if video["id"] in data.get("diagnostic_videos", [])
                else "development-source",
                "outcome": video.get("outcome"),
                "source_sha256": records[video["id"]]["identity"]["source"],
                "segments": segments,
            },
        )
        with (path / "predictions.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "time_s",
                    "candidate",
                    "raw_top_class",
                    "uncalibrated_confidence",
                    "perception_present",
                ]
            )
            for time, label, prob, present in zip(
                times[ends], candidates, probs, evidence, strict=True
            ):
                writer.writerow(
                    [
                        round(float(time), 3),
                        label,
                        data["labels"][int(prob.argmax())]["id"],
                        float(prob.max()),
                        bool(present),
                    ]
                )


def main() -> None:
    import torch
    from real_lab_training import label_support
    from safetensors.torch import save_file
    from vla_probe_model import classification_metrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=ROOT / "ml/annotations/real-lab-20261026.json",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=ROOT
        / "output/action-model/model1-v3-round9-qy-w20-s20260817/action-baseline.pt",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output/action-continue-20261026/run-v1"
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261026)
    args = parser.parse_args()
    if (args.output / "candidate.onnx").exists():
        raise FileExistsError(
            "Choose a new output directory to preserve an existing candidate"
        )
    torch.set_num_threads(4)
    if (
        digest(args.base) != BASE_SHA256
        or digest(ROOT / "backend/models/actions/mechanics/action.onnx")
        != BASE_ONNX_SHA256
    ):
        raise ValueError(
            "The initial checkpoint must match the project's installed action model"
        )
    detector_path = ROOT / "backend/models/actions/mechanics/detector.onnx"
    if digest(detector_path) != DETECTOR_SHA256:
        raise ValueError("Original equipment detector hash mismatch")
    config_path = (
        ROOT
        / "projects_backup_20260907/public/models/lab-yolo/detector-legacy-config.json"
    )
    detector_config = json.loads(config_path.read_text(encoding="utf-8"))
    data = load_annotations(args.annotations)
    state = torch.load(args.base, map_location="cpu", weights_only=True)
    original = inherit_action_model(state, 6, args.seed)
    # Restore the original six outputs for a numeric ONNX-vs-checkpoint identity check.
    original.load_state_dict(state, strict=True)
    base_session = session(ROOT / "backend/models/actions/mechanics/action.onnx")
    checks = [
        np.zeros((1, 285, 12), np.float32),
        np.ones((1, 285, 12), np.float32) * 0.2,
    ]
    differences = []
    for x in checks:
        with torch.no_grad():
            expected = original(torch.from_numpy(x)).numpy()
        observed = base_session.run(None, {base_session.get_inputs()[0].name: x})[0]
        differences.append(float(np.abs(expected - observed).max()))
        np.testing.assert_allclose(expected, observed, atol=2e-5, rtol=2e-5)
    records = {}
    detector = session(detector_path)
    for video in data["videos"]:
        print(f"Project pose/hand/object features: {video['id']}", flush=True)
        records[video["id"]] = load_project_features(
            video,
            args.source_dir,
            args.output.parent / "feature-cache",
            detector,
            detector_config,
        )
    splits = arrays(data, records)
    model = inherit_action_model(state, len(data["labels"]), args.seed)
    fit = train_classifier(model, splits, args.epochs, args.seed)
    if not frozen_state_equal(model, state):
        raise RuntimeError("Original temporal weights or normalization changed")
    data["labels"] = label_support(
        data["labels"], splits["train"]["y"], splits["validation"]["y"]
    )
    metrics, prediction_rows = {}, []
    for role in ("train", "validation", "diagnostic"):
        split = splits[role]
        if not len(split["y"]):
            metrics[role] = None
            continue
        probs = probabilities(model, split["x"])
        metric = classification_metrics(
            split["y"], probs.argmax(1), class_count=len(data["labels"])
        )
        present = perception_mask(split["x"])
        metric["perception_coverage"] = float(present.mean())
        for row, label in zip(metric["per_class"], data["labels"], strict=True):
            row.update(label)
        metrics[role] = metric
        for row, y, prob, evidence in zip(
            split["rows"], split["y"], probs, present, strict=True
        ):
            prediction_rows.append(
                {
                    **row,
                    "role": role,
                    "truth": data["labels"][y]["id"],
                    "prediction": data["labels"][int(prob.argmax())]["id"],
                    "confidence": float(prob.max()),
                    "perception_present": bool(evidence),
                }
            )
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(args.output / "action.safetensors"))
    torch.save(model.state_dict(), args.output / "action-baseline.pt")
    torch.onnx.export(
        model,
        torch.zeros((1, 285, 12)),
        args.output / "candidate.onnx",
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    exported = session(args.output / "candidate.onnx")
    probe = (
        splits["diagnostic"] if len(splits["diagnostic"]["y"]) else splits["validation"]
    )["x"][:3]
    with torch.no_grad():
        expected = model(torch.from_numpy(probe)).numpy()
    observed = exported.run(None, {"input": probe})[0]
    np.testing.assert_allclose(expected, observed, rtol=2e-4, atol=2e-4)
    shutil.copyfile(args.base, args.output / "initial-action-state.pt")
    shutil.copyfile(
        ROOT / "backend/models/actions/mechanics/action.onnx",
        args.output / "base-action.onnx",
    )
    shutil.copyfile(detector_path, args.output / "detector.onnx")
    shutil.copyfile(config_path, args.output / "detector-config.json")
    shutil.copyfile(args.annotations, args.output / "annotations.json")
    report = {
        "model_family": "existing-project-TemporalActionNet",
        "status": "incremental-action-candidate",
        "scoring_enabled": False,
        "independent_test_available": False,
        "base_checkpoint": str(args.base),
        "base_checkpoint_sha256": BASE_SHA256,
        "base_onnx_sha256": BASE_ONNX_SHA256,
        "base_onnx_max_abs_difference": max(differences),
        "export_max_abs_difference": float(np.abs(expected - observed).max()),
        "inheritance": {
            "strictly_loaded_keys": list(state),
            "replaced_keys": ["classifier.3.weight", "classifier.3.bias"],
            "frozen_weights_and_normalization_exactly_unchanged": True,
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
        },
        "input": {
            "feature_size": 285,
            "sequence_length": 12,
            "fps": 10,
            "layout": "BCT",
        },
        "protocol": PROTOCOL,
        "labels": data["labels"],
        "fit": fit,
        "metrics": metrics,
        "annotation_sha256": digest(args.annotations),
        "source_and_feature_records": [
            {
                **v,
                **{
                    k: value
                    for k, value in records[v["id"]].items()
                    if k not in {"features", "times"}
                },
            }
            for v in data["videos"]
        ],
        "limitations": [
            "Validation shares recording sessions with training.",
            "alum-03 is a previously examined diagnostic video, not an independent test.",
            "Original five equipment features describe pendulum tools; chemical and microscopic equipment have not been added to that representation.",
            "Missing body/hand evidence makes these close-up videos difficult for the existing model.",
            "Operation correctness and experimental outcomes are not training targets.",
        ],
    }
    write_json(args.output / "training-report.json", report)
    write_json(args.output / "annotation-audit.json", {"segments": splits["audit"]})
    write_json(
        args.output / "action-config.json",
        {
            "model_family": "TemporalActionNet",
            "protocol": PROTOCOL,
            "labels": data["labels"],
            "input": report["input"],
            "output": "13 semantic logits; apply softmax",
            "scoring_enabled": False,
            "onnx_sha256": digest(args.output / "candidate.onnx"),
            "state_sha256": digest(args.output / "action.safetensors"),
            "base_checkpoint_sha256": BASE_SHA256,
        },
    )
    with (args.output / "evaluation-predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    emit_timelines(model, data, records, args.output)
    print(
        json.dumps(
            {
                role: {
                    key: metric[key]
                    for key in (
                        "samples",
                        "accuracy",
                        "macro_f1_supported_classes",
                        "perception_coverage",
                    )
                }
                if metric
                else None
                for role, metric in metrics.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
