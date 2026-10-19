"""Exercise caching, provenance and the head-training command without network access."""

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from run_vla_probe import extract_features, load_feature_archive, train_cached


class DummyBackbone:
    protocol: ClassVar[dict] = {
        "schema": "test-only",
        "model_revision": "fixture",
        "trainable_backbone_parameters": 0,
    }

    def __init__(self):
        self.calls = 0

    def encode(self, paths):
        self.calls += len(paths)
        return np.array(
            [[float(Path(path).read_bytes()[0]), 2.0, 3.0, 4.0] for path in paths],
            dtype=np.float32,
        )


def test_extraction_reuses_content_cache_and_invalidates_changed_images(tmp_path):
    images = [tmp_path / f"{index}.jpg" for index in range(3)]
    for index, path in enumerate(images):
        path.write_bytes(bytes([index + 1]))
    samples = [
        {
            "id": "a",
            "source_id": "a",
            "split": "train",
            "label_id": 0,
            "frames": [str(path) for path in images],
        }
    ]
    model = DummyBackbone()
    output = tmp_path / "features.npz"
    extract_features(
        samples, model, tmp_path / "cache", output, manifest_sha="fixture", batch_size=2
    )
    assert model.calls == 3
    x, metadata = load_feature_archive(output)
    assert x.shape == (1, 3, 4)
    assert metadata["manifest_sha256"] == "fixture"
    extract_features(
        samples, model, tmp_path / "cache", output, manifest_sha="fixture", batch_size=2
    )
    assert model.calls == 3
    images[0].write_bytes(bytes([9]))
    extract_features(
        samples, model, tmp_path / "cache", output, manifest_sha="fixture", batch_size=2
    )
    assert model.calls == 4
    assert load_feature_archive(output)[0][0, 0, 0] == 9


def archive_fixture(path, *, overlap=False):
    rng = np.random.default_rng(3)
    samples, features = [], []
    for split in ("train", "validation", "test"):
        for label in range(6):
            samples.append(
                {
                    "id": f"{split}:{label}",
                    "split": split,
                    "source_id": "same" if overlap else split,
                    "dataset_id": split,
                    "start_s": label * 2.0,
                    "end_s": label * 2 + 1.0,
                    "label_id": label,
                    "frames": ["a", "b", "c"],
                }
            )
            features.append(rng.normal(label, 0.01, (3, 4)))
    np.savez_compressed(
        path,
        x=np.asarray(features, dtype=np.float32),
        labels=np.array([sample["label_id"] for sample in samples]),
        metadata=json.dumps(
            {
                "samples": samples,
                "protocol": DummyBackbone.protocol,
                "manifest_sha256": "fixture",
            }
        ),
    )


def test_training_writes_reloadable_head_and_all_split_predictions(tmp_path):
    path = tmp_path / "features.npz"
    archive_fixture(path)
    report = train_cached(path, tmp_path / "run", epochs=3, seed=3)
    assert report["training"]["selection_split"] == "validation"
    assert set(report["splits"]) == {"train", "validation", "test"}
    assert report["scoring_enabled"] is False
    assert (tmp_path / "run/head.safetensors").is_file()
    assert (tmp_path / "run/predictions.csv").is_file()
    assert (tmp_path / "run/head-config.json").is_file()


def test_archive_rejects_source_leakage_before_training(tmp_path):
    path = tmp_path / "bad.npz"
    archive_fixture(path, overlap=True)
    with pytest.raises(ValueError, match="source.*split"):
        load_feature_archive(path)


def test_archive_rejects_mismatched_labels_and_nonfinite_features(tmp_path):
    path = tmp_path / "bad.npz"
    archive_fixture(path)
    with np.load(path, allow_pickle=False) as stored:
        x, labels, metadata = stored["x"], stored["labels"], stored["metadata"]
    labels[0] = 5
    np.savez_compressed(path, x=x, labels=labels, metadata=metadata)
    with pytest.raises(ValueError, match="label"):
        load_feature_archive(path)
    labels[0] = 0
    x[0, 0, 0] = np.nan
    np.savez_compressed(path, x=x, labels=labels, metadata=metadata)
    with pytest.raises(ValueError, match="finite"):
        load_feature_archive(path)
