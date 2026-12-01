"""Keep weak titration windows semantic, causal, and source-isolated."""

import hashlib
import json

import numpy as np
import onnxruntime as ort
import pytest
import torch
from train_titration_semantic_probe import (
    LABELS,
    SemanticHead,
    load_annotations,
    make_rows,
)


def data():
    segments = [
        {"start_s": i * 25, "end_s": i * 25 + 20, "label_id": label}
        for i, label in enumerate(LABELS)
    ]
    return {
        "videos": [
            {"id": "source-a", "role": "train", "segments": segments},
            {"id": "source-b", "role": "test", "segments": segments},
        ]
    }


def test_rows_do_not_share_observations_across_roles_or_label_unknown_gaps():
    document = data()
    rows = make_rows(document)
    observed = {
        role: {(r["video_id"], t) for r in items for t in r["context_times_s"]}
        for role, items in rows.items()
    }
    assert not observed["train"] & observed["validation"]
    assert not observed["train"] & observed["test"]
    videos = {v["id"]: v for v in document["videos"]}
    for items in rows.values():
        for row in items:
            segment = videos[row["video_id"]]["segments"][row["segment"]]
            assert segment["start_s"] <= min(row["context_times_s"])
            assert max(row["context_times_s"]) == row["time_s"] < segment["end_s"]
    assert {r["video_id"] for r in rows["test"]} == {"source-b"}


def test_declared_action_must_have_training_evidence():
    document = data()
    document["videos"][0]["segments"] = document["videos"][0]["segments"][:-1]
    with pytest.raises(ValueError, match="actual training support"):
        make_rows(document)


def test_different_sources_cannot_share_cache_identifier(tmp_path):
    videos = []
    for index, role in enumerate(("train", "test")):
        path = tmp_path / f"source-{index}.mp4"
        path.write_bytes(bytes([index]))
        videos.append(
            {
                "id": "same-id",
                "role": role,
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "segments": [{"start_s": 0, "end_s": 5, "label_id": "background"}],
            }
        )
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {"training_permission": "research_weak_labels_only", "videos": videos}
        )
    )
    with pytest.raises(ValueError, match="Duplicate video identifier"):
        load_annotations(path)


def test_export_embeds_train_normalization(tmp_path):
    torch.manual_seed(3)
    model = SemanticHead(np.ones(4608), np.full(4608, 0.5), 128).eval()
    x = torch.randn(1, 3, 1536)
    path = tmp_path / "head.onnx"
    torch.onnx.export(
        model,
        x,
        path,
        input_names=["features"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    with torch.inference_mode():
        expected = model(x).numpy()
    np.testing.assert_allclose(
        session.run(None, {"features": x.numpy()})[0], expected, atol=3e-4, rtol=3e-4
    )
