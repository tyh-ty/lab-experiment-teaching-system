"""Matched-clip comparison rejects mismatches rather than changing evaluation sets."""

import csv
import hashlib
import json
from types import SimpleNamespace

import compare_vla_probe_baseline as compare
import numpy as np
import pytest
from vla_probe_data import ACTION_IDS, LABELS


def write_predictions(path, samples, **changes):
    rows = [
        {
            "id": sample["id"],
            "split": sample["split"],
            "dataset_id": sample["dataset_id"],
            "start_s": sample["start_s"],
            "end_s": sample["end_s"],
            "truth_id": sample["label_id"],
            "predicted_id": sample["label_id"],
            "confidence": 0.8,
            **changes,
        }
        for sample in samples
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def sample(identifier="test:10", **changes):
    return {
        "id": identifier,
        "dataset_id": "test",
        "source_id": "source-test",
        "split": "test",
        "start_s": 1.0,
        "end_s": 2.0,
        "label_id": 1,
        "frames": ["first.jpg", "last.jpg"],
        **changes,
    }


def test_prediction_join_is_by_id_not_row_order_and_reads_test_only(tmp_path):
    samples = [sample(), sample("test:20", start_s=3.0, end_s=4.0)]
    path = write_predictions(
        tmp_path / "predictions.csv",
        [sample("train:1", split="train"), *reversed(samples)],
    )
    matched = compare.match_test_predictions(samples, path)
    assert [row["id"] for row in matched] == [item["id"] for item in samples]
    assert matched[0]["predicted_id"] == 1


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"truth_id": 2}, "truth"),
        ({"end_s": 2.2}, "end_s"),
        ({"dataset_id": "other"}, "dataset"),
        ({"predicted_id": 6}, "class"),
        ({"confidence": "nan"}, "confidence"),
        ({"start_s": "nan"}, "start_s"),
    ],
)
def test_prediction_mismatches_fail(tmp_path, changes, match):
    samples = [sample()]
    path = write_predictions(tmp_path / "predictions.csv", samples, **changes)
    with pytest.raises(ValueError, match=match):
        compare.match_test_predictions(samples, path)


@pytest.mark.parametrize("rows", [[], [sample(), sample()], [sample("other")]])
def test_missing_duplicate_or_extra_test_clip_fails(tmp_path, rows):
    path = tmp_path / "predictions.csv"
    if rows:
        write_predictions(path, rows)
    else:
        path.write_text(
            "id,split,dataset_id,start_s,end_s,truth_id,predicted_id,confidence\n"
        )
    with pytest.raises(ValueError):
        compare.match_test_predictions([sample()], path)


def test_feature_labels_and_metadata_must_match(tmp_path):
    path = tmp_path / "features.npz"
    np.savez(
        path,
        x=np.zeros((1, 2, 3)),
        labels=[2],
        metadata=json.dumps({"samples": [sample()], "protocol": {}}),
    )
    with pytest.raises(ValueError, match="label"):
        compare.load_test_samples(path)


def test_feature_test_ids_cannot_duplicate(tmp_path):
    path = tmp_path / "features.npz"
    np.savez(
        path,
        x=np.zeros((2, 2, 3)),
        labels=[1, 1],
        metadata=json.dumps({"samples": [sample(), sample()], "protocol": {}}),
    )
    with pytest.raises(ValueError, match="Duplicate"):
        compare.load_test_samples(path)


def test_endpoint_window_is_inclusive_bct_and_uses_all_12_frames():
    features = np.repeat(np.arange(40, dtype=np.float32)[:, None], 285, axis=1)
    window = compare.endpoint_window(features, 2.0)
    assert window.shape == (1, 285, 12)
    np.testing.assert_array_equal(window[0, 0], np.arange(9, 21))


@pytest.mark.parametrize("endpoint", [0.0, 1.0, 4.0, float("nan")])
def test_endpoint_outside_full_context_is_rejected(endpoint):
    with pytest.raises(ValueError, match="endpoint"):
        compare.endpoint_window(np.zeros((40, 285), dtype=np.float32), endpoint)


def comparison_fixture(tmp_path):
    entries, samples = [], []
    for split in ("train", "validation", "test"):
        directory = tmp_path / "datasets" / split
        media = directory / "mediapipe_action_lite_hands"
        media.mkdir(parents=True)
        for name in ("mediapipe_pose_full33.csv", "skeleton_hands42.csv"):
            (media / name).write_text("cache")
        annotations = directory / "action_segments.csv"
        annotations.write_text(
            "start_s,end_s,step_label\n0,4,测量摆长\n", encoding="utf-8"
        )
        np.savez(
            directory / "action_object_features_5fps.npz", features=np.zeros((20, 25))
        )
        entries.append(
            {
                "id": split,
                "directory": f"datasets/{split}",
                "split": split,
                "sourceId": f"source-{split}",
                "annotationSha256": hashlib.sha256(
                    annotations.read_bytes()
                ).hexdigest(),
            }
        )
        samples.append(
            sample(
                f"{split}:10",
                dataset_id=split,
                source_id=f"source-{split}",
                split=split,
            )
        )
    probe = tmp_path / "output/vla-probe"
    probe.mkdir(parents=True)
    (probe / "manifest.json").write_text(
        json.dumps({"schemaVersion": 1, "labels": LABELS, "datasets": entries}),
        encoding="utf-8",
    )
    features_path = probe / "features.npz"
    np.savez(
        features_path,
        x=np.zeros((3, 2, 3)),
        labels=[1, 1, 1],
        metadata=json.dumps({"samples": samples, "protocol": {"test": "fixture"}}),
    )
    predictions_path = write_predictions(probe / "predictions.csv", samples)
    model_dir = tmp_path / "backend/models/actions/mechanics"
    model_dir.mkdir(parents=True)
    model_path = model_dir / "action.onnx"
    model_path.write_bytes(b"fake-onxx-for-session-stub")
    (model_dir / "action-config.json").write_text(
        json.dumps(
            {
                "model": model_path.name,
                "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "labels": LABELS,
                "actionIds": ACTION_IDS,
                "featureSchema": "pendulum-person-pose-hand-hybrid-v3",
                "input": {
                    "name": "input",
                    "sequenceLength": 12,
                    "featureSize": 285,
                    "layout": "BCT",
                },
                "output": {"name": "output", "activation": "softmax"},
            }
        ),
        encoding="utf-8",
    )
    return features_path, predictions_path


def test_comparison_uses_installed_schema_cpu_threads_and_exact_test_clips(
    tmp_path, monkeypatch
):
    features_path, predictions_path = comparison_fixture(tmp_path)
    calls = []

    def fake_load(spec, model_path, config_path, rebuild_object_cache, feature_schema):
        calls.append((spec.dataset_id, rebuild_object_cache, feature_schema))
        return np.repeat(np.arange(40, dtype=np.float32)[:, None], 285, axis=1), [
            SimpleNamespace(start_s=0.0, end_s=4.0, label_index=1)
        ]

    class FakeSession:
        def __init__(self, path, sess_options, providers):
            assert providers == ["CPUExecutionProvider"]
            assert sess_options.intra_op_num_threads == 2
            assert sess_options.inter_op_num_threads == 2

        def run(self, names, feed):
            assert names == ["output"]
            np.testing.assert_array_equal(feed["input"][0, 0], np.arange(9, 21))
            return [
                np.array(
                    [[-1001.0, -1002.0, -1000.0, -1003.0, -1004.0, -1005.0]],
                    dtype=np.float32,
                )
            ]

    monkeypatch.setattr(compare, "load_dataset_features", fake_load)
    monkeypatch.setattr(compare.ort, "InferenceSession", FakeSession)
    report = compare.compare_models(tmp_path, features_path, predictions_path)
    assert calls == [("test", False, "pendulum-person-pose-hand-hybrid-v3")]
    assert report["baseline_metrics"]["accuracy"] == 0.0
    assert report["probe_metrics"]["accuracy"] == 1.0
    assert report["matched_test_ids"] == ["test:10"]
    assert report["baseline_metrics"]["per_class"][1]["accuracy"] == 0.0
    assert report["predictions"][0]["baseline_confidence"] == pytest.approx(
        1.0 / np.exp(np.array([-1.0, -2.0, 0.0, -3.0, -4.0, -5.0])).sum()
    )


def test_model_hash_change_fails_before_inference(tmp_path):
    features_path, predictions_path = comparison_fixture(tmp_path)
    (tmp_path / "backend/models/actions/mechanics/action.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        compare.compare_models(tmp_path, features_path, predictions_path)


def test_missing_baseline_cache_is_not_rebuilt(tmp_path, monkeypatch):
    features_path, predictions_path = comparison_fixture(tmp_path)
    (tmp_path / "datasets/test/action_object_features_5fps.npz").unlink()
    with pytest.raises(FileNotFoundError, match="cache"):
        compare.compare_models(tmp_path, features_path, predictions_path)
