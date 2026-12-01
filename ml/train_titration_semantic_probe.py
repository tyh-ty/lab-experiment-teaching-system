"""Train a limited titration action probe from explicitly reviewed weak labels.

The three visible actions and background are semantic classes, not ordinal step
slots. This research probe never changes service models or produces grades.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from lab_operation_image_probe import load_backbone
from real_lab_training import digest, image_views, write_json
from safetensors.torch import load_file, save_file
from torch import nn
from vla_probe_model import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("background", "transfer_sample", "add_indicator", "titrate")
NAMES = ("背景/讲解画面", "量取待测液于锥形瓶", "加入指示剂", "滴定操作")
WEIGHTS = ROOT / "output/real-lab-training-20261026/run-v1/backbone.safetensors"
SEED = 20261031
FPS = 2


def load_annotations(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("training_permission") != "research_weak_labels_only":
        raise ValueError(
            "Only explicitly permitted research weak annotations are supported"
        )
    hashes, roles, identifiers = set(), set(), set()
    for video in data["videos"]:
        if video["id"] in identifiers:
            raise ValueError("Duplicate video identifier")
        identifiers.add(video["id"])
        source = Path(video["path"])
        if not source.is_absolute():
            source = ROOT / source
        video["path"] = str(source.resolve())
        if video["role"] not in ("train", "test"):
            raise ValueError("Unknown source role")
        roles.add(video["role"])
        checksum = digest(source)
        if checksum != video["sha256"] or checksum in hashes:
            raise ValueError("Video checksum mismatch or duplicate source")
        hashes.add(checksum)
        segments = sorted(video["segments"], key=lambda s: s["start_s"])
        for index, segment in enumerate(segments):
            start, end = segment["start_s"], segment["end_s"]
            if (
                not np.isfinite([start, end]).all()
                or start < 0
                or end <= start
                or segment["label_id"] not in LABELS
            ):
                raise ValueError("Invalid semantic interval")
            if index and segments[index - 1]["end_s"] > start:
                raise ValueError("Overlapping semantic intervals")
        video["segments"] = segments
    if roles != {"train", "test"}:
        raise ValueError("Both isolated train and test sources are required")
    return data


def make_rows(data: dict) -> dict:
    """Use full held-out segments when possible, otherwise guarded time blocks."""
    rows = {role: [] for role in ("train", "validation", "test")}
    for video in data["videos"]:
        by_label = defaultdict(list)
        for index, segment in enumerate(video["segments"]):
            by_label[segment["label_id"]].append(index)
        held = {indices[-1] for indices in by_label.values() if len(indices) >= 2}
        for index, segment in enumerate(video["segments"]):
            start, end = segment["start_s"], segment["end_s"]
            times = np.arange(np.ceil((start + 1) * FPS) / FPS, end, 1 / FPS)
            boundary = start + (end - start) * 0.7
            for endpoint in times:
                if video["role"] == "test":
                    role = "test"
                elif index in held:
                    role = "validation"
                elif len(by_label[segment["label_id"]]) == 1 and end - start >= 12:
                    if endpoint <= boundary - 1:
                        role = "train"
                    elif endpoint >= boundary + 2:
                        role = "validation"
                    else:
                        continue
                else:
                    role = "train"
                rows[role].append(
                    {
                        "video_id": video["id"],
                        "segment": index,
                        "time_s": float(endpoint),
                        "label": LABELS.index(segment["label_id"]),
                        "context_times_s": [
                            float(endpoint - 1),
                            float(endpoint - 0.5),
                            float(endpoint),
                        ],
                    }
                )
    for role, items in rows.items():
        if not items:
            raise ValueError(f"No valid windows in {role}")
    train_frames = {
        (r["video_id"], t) for r in rows["train"] for t in r["context_times_s"]
    }
    for role in ("validation", "test"):
        frames = {(r["video_id"], t) for r in rows[role] for t in r["context_times_s"]}
        if train_frames & frames:
            raise ValueError("Observed frame overlap between training and evaluation")
    if {r["label"] for r in rows["train"]} != set(range(len(LABELS))):
        raise ValueError("All declared visible classes require actual training support")
    return rows


def encode_times(
    video: Path, targets: np.ndarray, backbone: nn.Module, device
) -> tuple:
    capture = cv2.VideoCapture(str(video))
    chunks, observed, views = [], [], []
    try:
        if not capture.isOpened():
            raise ValueError(f"Unreadable video: {video}")
        for target in targets:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(target) * 1000)
            ok, frame = capture.read()
            actual = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or not np.isfinite(actual) or abs(actual - target) > 0.08:
                raise ValueError(
                    f"Decoded frame does not match requested timestamp {target}"
                )
            if observed and actual <= observed[-1]:
                raise ValueError("Non-increasing decoded observations")
            observed.append(actual)
            views.append(image_views(frame))
            if len(views) == 24:
                with (
                    torch.inference_mode(),
                    torch.autocast(device.type, enabled=device.type == "cuda"),
                ):
                    encoded = (
                        backbone(torch.from_numpy(np.concatenate(views)).to(device))
                        .float()
                        .cpu()
                        .numpy()
                    )
                chunks.append(encoded.reshape(len(views), 1536))
                views = []
        if views:
            with (
                torch.inference_mode(),
                torch.autocast(device.type, enabled=device.type == "cuda"),
            ):
                encoded = (
                    backbone(torch.from_numpy(np.concatenate(views)).to(device))
                    .float()
                    .cpu()
                    .numpy()
                )
            chunks.append(encoded.reshape(len(views), 1536))
    finally:
        capture.release()
    features = np.concatenate(chunks)
    if features.shape != (len(targets), 1536) or not np.isfinite(features).all():
        raise ValueError("Invalid image features")
    return features, np.asarray(observed)


def prepare(data, rows, output, device):
    backbone = load_backbone(WEIGHTS, device)
    encoded, provenance = {}, []
    transform_hash = hashlib.sha256(inspect.getsource(image_views).encode()).hexdigest()
    for video in data["videos"]:
        times = np.asarray(
            sorted(
                {
                    t
                    for role in rows.values()
                    for row in role
                    if row["video_id"] == video["id"]
                    for t in row["context_times_s"]
                }
            )
        )
        features, observed = encode_times(Path(video["path"]), times, backbone, device)
        path = output / f"{video['id']}-features.npz"
        np.savez_compressed(
            path, target_times=times, observed_times=observed, features=features
        )
        encoded[video["id"]] = (times, features)
        provenance.append(
            {
                "video_id": video["id"],
                "source_sha256": video["sha256"],
                "cache_sha256": digest(path),
                "backbone_sha256": digest(WEIGHTS),
                "transform_sha256": transform_hash,
                "frames": len(times),
                "maximum_timestamp_jitter_s": float(np.abs(observed - times).max()),
            }
        )
        print("Encoded", video["id"], len(times), flush=True)
    splits = {}
    for role, items in rows.items():
        windows = []
        for row in items:
            times, features = encoded[row["video_id"]]
            positions = np.searchsorted(times, row["context_times_s"])
            np.testing.assert_array_equal(times[positions], row["context_times_s"])
            windows.append(features[positions])
        splits[role] = {
            "x": np.stack(windows).astype(np.float32),
            "y": np.asarray([r["label"] for r in items]),
            "rows": items,
        }
    return splits, provenance


class SemanticHead(nn.Module):
    def __init__(self, mean, std, hidden=0):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean).float().clone())
        self.register_buffer("std", torch.as_tensor(std).float().clone())
        self.head = (
            nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(4608, hidden),
                nn.GELU(),
                nn.Dropout(0.4),
                nn.Linear(hidden, len(LABELS)),
            )
            if hidden
            else nn.Sequential(nn.Dropout(0.4), nn.Linear(4608, len(LABELS)))
        )

    def forward(self, features):
        summary = torch.cat(
            [features.mean(1), features[:, -1], features[:, -1] - features[:, 0]], dim=1
        )
        return self.head((summary - self.mean) / self.std)


def infer(model, x, device):
    model.to(device).eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model(torch.from_numpy(x[i : i + 128]).to(device)).cpu()
                for i in range(0, len(x), 128)
            ]
        ).numpy()


def metric(split, scores):
    return classification_metrics(split["y"], scores.argmax(1), class_count=len(LABELS))


def fit(train, validation, output, device):
    raw = train["x"]
    summary = np.concatenate([raw.mean(1), raw[:, -1], raw[:, -1] - raw[:, 0]], axis=1)
    mean, std = summary.mean(0), np.maximum(summary.std(0), 0.1)
    x, y = torch.from_numpy(raw).to(device), torch.from_numpy(train["y"]).to(device)
    counts = np.bincount(train["y"], minlength=len(LABELS))
    weights = torch.from_numpy((1 / np.sqrt(counts)).astype(np.float32)).to(device)
    winner, best_key, selection, trials = None, (-1, -1), None, []
    complete_validation = set(validation["y"].tolist()) == set(range(len(LABELS)))
    # A background-only holdout cannot select an action classifier. Precommit to
    # the simpler linear head and final epoch when action validation is absent.
    for hidden in (0, 128) if complete_validation else (0,):
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        model = SemanticHead(mean, std, hidden).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 40)
        history = []
        for epoch in range(1, 41):
            model.train()
            for indices in torch.randperm(len(y), generator=generator).split(64):
                indices = indices.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(
                    model(x[indices]), y[indices], weight=weights, label_smoothing=0.05
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite weak-label training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
            scheduler.step()
            score = metric(validation, infer(model, validation["x"], device))
            history.append({"epoch": epoch, "validation": score})
            ranking = (score["macro_f1_supported_classes"], score["accuracy"])
            if (complete_validation and ranking > best_key) or (
                not complete_validation and epoch == 40
            ):
                best_key, winner = ranking, copy.deepcopy(model).cpu()
                selection = {
                    "hidden": hidden,
                    "epoch": epoch,
                    "policy": "validation_macro_f1"
                    if complete_validation
                    else "fixed_linear_40_epochs_insufficient_action_validation",
                    "action_validation_complete": complete_validation,
                }
        trials.append({"hidden": hidden, "history": history})
    write_json(output / "training-history.json", trials)
    return winner, selection


def train(args):
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    args.output.mkdir(parents=True)
    shutil.copyfile(Path(__file__), args.output / "training-source.py")
    data = load_annotations(args.annotations)
    shutil.copyfile(args.annotations, args.output / "annotations.json")
    rows = make_rows(data)
    write_json(args.output / "window-roles.json", rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    splits, provenance = prepare(data, rows, args.output, device)
    selected, selection = fit(
        splits["train"], splits["validation"], args.output, device
    )
    write_json(args.output / "selection.json", selection)
    candidate = args.output / "candidate"
    candidate.mkdir()
    save_file(selected.state_dict(), str(candidate / "head.safetensors"))
    selected.cpu().eval()
    torch.onnx.export(
        selected,
        torch.from_numpy(splits["validation"]["x"][:1]),
        candidate / "head.onnx",
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    shutil.copyfile(WEIGHTS, candidate / "backbone.safetensors")
    config = {
        "experiment_id": "titration",
        "labels": [{"id": i, "name": n} for i, n in zip(LABELS, NAMES, strict=True)],
        "input": [1, 3, 1536],
        "fps": FPS,
        "context_seconds": 1.0,
        "timestamp_protocol": "nominal 2FPS endpoints, observed decoder timestamps retained; maximum permitted jitter 80ms",
        "selection": selection,
        "head_sha256": digest(candidate / "head.safetensors"),
        "onnx_sha256": digest(candidate / "head.onnx"),
        "backbone_sha256": digest(candidate / "backbone.safetensors"),
        "minimum_confidence": 0.65,
        "minimum_margin": 0.15,
        "automatic_deployment_allowed": False,
        "scoring_enabled": False,
        "unsupported_actions": [
            "check_burette",
            "fill_zero_burette",
            "half_drop",
            "record_data",
        ],
        "ground_truth_status": "AI-reviewed weak intervals, not teacher-confirmed ground truth",
    }
    write_json(candidate / "config.json", config)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    runtime = ort.InferenceSession(
        str(candidate / "head.onnx"), options, providers=["CPUExecutionProvider"]
    )
    results, errors = {}, []
    for role, split in splits.items():
        scores = infer(selected, split["x"], torch.device("cpu"))
        results[role] = metric(split, scores)
        with (args.output / f"{role}-predictions.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["video_id", "segment", "time_s", "truth", "prediction"],
            )
            writer.writeheader()
            for row, observed in zip(split["rows"], scores.argmax(1), strict=True):
                writer.writerow(
                    {
                        "video_id": row["video_id"],
                        "segment": row["segment"],
                        "time_s": row["time_s"],
                        "truth": LABELS[row["label"]],
                        "prediction": LABELS[int(observed)],
                    }
                )
        for x, expected in zip(split["x"][:16], scores[:16], strict=True):
            actual = runtime.run(None, {"features": x[None]})[0][0]
            np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)
            errors.append(float(np.abs(actual - expected).max()))
    reloaded = SemanticHead(selected.mean, selected.std, selection["hidden"])
    reloaded.load_state_dict(
        load_file(str(candidate / "head.safetensors")), strict=True
    )
    np.testing.assert_array_equal(
        infer(reloaded, splits["test"]["x"], torch.device("cpu")),
        infer(selected, splits["test"]["x"], torch.device("cpu")),
    )
    report = {
        "status": "limited-semantic-research-probe",
        "metrics": results,
        "selection": selection,
        "labels": config["labels"],
        "unsupported_actions": config["unsupported_actions"],
        "provenance": provenance,
        "source_snapshot_sha256": digest(args.output / "training-source.py"),
        "annotation_sha256": digest(args.annotations),
        "onnx_max_abs_error": max(errors),
        "scoring_enabled": False,
        "service_default_changed": False,
        "limitations": [
            "Only three visible target actions and background have research labels.",
            "Labels were reviewed by AI, not confirmed by a teacher.",
            "Validation shares one recording source; held-out source is one public teaching video.",
            "Old six generic step-slot metrics are not comparable to these semantic labels.",
            "Nominal sample endpoints allow decoder timestamp jitter up to 80ms; caches retain actual observation times.",
        ],
    }
    write_json(args.output / "report.json", report)
    print(json.dumps({r: m["accuracy"] for r, m in results.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    train(parser.parse_args())
