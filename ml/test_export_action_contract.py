"""Batch adapter boundaries and parity with the installed probability/segment pipeline."""
import json

import export_action_contract as export
import numpy as np
import pytest


def manifest(tmp_path, items):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"items": items}), encoding="utf-8")
    return path


@pytest.mark.parametrize("item", [
    {"id": "../escape", "video": "v.mp4", "experiment_id": "mechanics"},
    {"id": "a", "video": "v.mp4", "rgb_features": "rgb.npy", "experiment_id": "mechanics"},
    {"id": "a", "rgb_features": "rgb.npy", "experiment_id": "mechanics"},
    {"id": "a", "video": "v.mp4", "allowed_actions": "weigh"},
])
def test_manifest_rejects_ambiguous_or_invalid_inputs(tmp_path, item):
    with pytest.raises(ValueError):
        export.read_manifest(manifest(tmp_path, [item]))


def test_manifest_rejects_duplicate_ids(tmp_path):
    item = {"id": "a", "video": "v.mp4", "experiment_id": "mechanics"}
    with pytest.raises(ValueError, match="unique"):
        export.read_manifest(manifest(tmp_path, [item, item]))


def test_manifest_rejects_nonfinite_json(tmp_path):
    item = {"id": "a", "video": "v.mp4", "experiment_id": "mechanics", "extra": float("nan")}
    with pytest.raises(ValueError, match="Nonfinite"):
        export.read_manifest(manifest(tmp_path, [item]))


def test_manifest_rejects_numeric_overflow_in_preserved_metadata(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"items":[{"id":"a","video":"v.mp4","experiment_id":"mechanics","extra":1e999}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Nonfinite"):
        export.read_manifest(path)


@pytest.mark.parametrize("name,value", [("DINO_BLEND_WEIGHT", "nan"), ("DINO_BLEND_TEMPERATURE", "0")])
def test_invalid_environment_options_fail_before_loading_models(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="Resolved"):
        export.resolve_options()


def test_features_reject_wrong_dimension_and_nan(tmp_path):
    with pytest.raises(ValueError):
        export.validate_rgb(np.zeros((3, 768), np.float32))
    bad = np.zeros((3, 1536), np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        export.validate_rgb(bad)
    path = tmp_path / "dino.npz"
    np.savez(path, **{"global": np.zeros((3, 1536)), "hand": np.zeros((2, 768)), "present": np.zeros(3, bool)})
    with pytest.raises(ValueError, match="hand"):
        export.validate_dino(path, 3)


def test_probability_contract_rejects_non_normalized_and_unordered_times():
    with pytest.raises(ValueError):
        export.validate_probabilities(np.ones((2, 3)), np.array([1.2, 1.7]), 3)
    with pytest.raises(ValueError):
        export.validate_probabilities(np.ones((2, 3)) / 3, np.array([1.7, 1.2]), 3)


def test_feature_only_fusion_refuses_missing_dino_features(tmp_path, monkeypatch):
    engine = object.__new__(export.Exporter)
    engine.options = export.served.build_parser().parse_args([
        "--video", "unused", "--work-dir", "unused", "--allowed", "weigh", "--action-model", "v3_dino_blend"])
    engine.actions = ["background", "weigh"]
    engine.device, engine.members = "cpu", []
    np.save(tmp_path / "rgb.npy", np.zeros((20, 1536), np.float32))
    monkeypatch.setattr(export.served, "classify", lambda *args: (np.array([[0.1, 0.9]]), np.array([1.2])))
    with pytest.raises(ValueError, match="requires aligned"):
        engine.export_one({"id": "a", "rgb_features": "rgb.npy", "allowed_actions": ["weigh"]}, tmp_path, tmp_path / "work", True)


def test_batch_exports_failure_and_returns_nonzero(tmp_path, monkeypatch):
    class FakeExporter:
        actions = ("background", "weigh")

        def snapshot(self):
            return {}

        def export_one(self, row, base, work, include_windows):
            assert not include_windows
            if row["id"] == "bad":
                raise RuntimeError("invalid video")
            return {"id": row["id"], "status": "ok", "observations": []}

    entries = [{"id": k, "video": "unused.mp4", "allowed_actions": ["weigh"]} for k in ("good", "bad")]
    source = manifest(tmp_path, entries)
    output = tmp_path / "result.json"
    monkeypatch.setattr(export, "Exporter", FakeExporter)
    monkeypatch.setattr(export.sys, "argv", ["export", "--manifest", str(source), "--output", str(output),
                                             "--work-dir", str(tmp_path / "work"), "--omit-windows"])
    assert export.main() == 1
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["summary"] == {"total": 2, "successful": 1, "failed": 1}
    assert result["results"][1]["error"]["message"] == "invalid video"
