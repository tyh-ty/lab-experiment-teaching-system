"""Behavioral checks for independent paired multi-camera evaluation."""
import pytest
from codex_multiview_eval import evaluate


def row(recording="a", truth="pour", baseline="pour", candidate="pour", **extra):
    return dict(recording_id=recording, event_id="e", time=0.0, truth=truth,
                baseline=baseline, candidate=candidate, accepted=candidate != "unknown",
                split="test", **extra)


def test_unknown_remains_wrong_and_coverage_is_separate():
    rows = [row(), row("b", candidate="unknown")]
    rows[1]["accepted"] = False
    result = evaluate({"classes": ["pour"], "rows": rows})
    assert result["test"]["candidate"]["accuracy"] == 0.5
    assert result["test"]["candidate"]["coverage"] == 0.5
    assert result["test"]["candidate"]["accepted_accuracy"] == 1


def test_train_test_recording_overlap_is_rejected():
    rows = [row(), row()]
    rows[1]["split"] = "train"
    with pytest.raises(ValueError, match="crosses splits"):
        evaluate({"classes": ["pour"], "rows": rows})


def test_same_source_with_different_ids_cannot_cross_splits():
    rows = [row(source_id="original"), row("b", source_id="original")]
    rows[1]["split"] = "dev"
    with pytest.raises(ValueError, match="crosses splits"):
        evaluate({"classes": ["pour"], "rows": rows})


def test_camera_rows_cannot_be_counted_twice():
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate({"classes": ["pour"], "rows": [row(), row()]})


def test_missing_truth_is_not_converted_to_background():
    result = evaluate({"classes": ["pour"], "rows": [row(truth=None)]})
    assert result["test"]["labeled_rows"] == 0
    assert result["test"]["unlabeled_rows"] == 1
    assert result["test"]["candidate"]["accuracy"] is None


def test_group_macro_prevents_long_video_dominance():
    rows = [row("short", baseline="unknown")]
    for i in range(9):
        entry = row("long", candidate="unknown")
        entry["time"] = float(i)
        rows.append(entry)
    result = evaluate({"classes": ["pour"], "rows": rows})["test"]
    assert result["candidate"]["accuracy"] == 0.1
    assert result["group_macro_candidate_accuracy"] == 0.5
    assert result["independent_recordings"] == 2


@pytest.mark.parametrize("change", [{"time": float("nan")}, {"truth": "invented"},
                                   {"accepted": "false"}, {"split": "bogus"}])
def test_malformed_rows_fail_loudly(change):
    entry = row()
    entry.update(change)
    with pytest.raises((ValueError, TypeError)):
        evaluate({"classes": ["pour"], "rows": [entry]})


def test_cli_hashes_input_and_refuses_overwrite(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys

    from codex_multiview_eval import main

    source = tmp_path / "predictions.json"
    source.write_text(json.dumps({"classes": ["pour"], "rows": [row()]}), encoding="utf-8")
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["eval", "--predictions", str(source), "--output", str(output)])
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        main()


@pytest.mark.parametrize("classes", [[], ["pour", "pour"], ["unknown"], [1]])
def test_invalid_class_vocabulary_rejected(classes):
    with pytest.raises(ValueError):
        evaluate({"classes": classes, "rows": []})


def test_one_recording_cannot_inflate_source_sample_size():
    rows = [row(source_id="one"), row(source_id="two")]
    rows[1]["time"] = 1
    with pytest.raises(ValueError, match="inconsistent source_id"):
        evaluate({"classes": ["pour"], "rows": rows})
