"""Unit tests for Wave 6 (optics) & Wave 7 (chem/bio) v5-VJEPA2 specialist packaging, routing, and accuracyNote."""

from __future__ import annotations

from pathlib import Path

import pytest

import experiment_evaluation as ev
import experiment_inference as inf


def test_wave6_7_packages_complete_and_routing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert inf.optics_v5_available() is True
    assert (inf.OPTICS_V5_DIR / "DEPLOYMENT.json").is_file()
    assert inf.chem_v5_available() is True
    assert (inf.CHEM_V5_DIR / "DEPLOYMENT.json").is_file()
    assert inf.bio_v5_available() is True
    assert (inf.BIO_V5_DIR / "DEPLOYMENT.json").is_file()

    monkeypatch.setenv("LAB_ENABLE_SPECIALISTS", "1")
    monkeypatch.setenv("LAB_OPTICS_MODEL", "wave6_v5")
    monkeypatch.setenv("LAB_CHEM_MODEL", "wave7_v5")
    monkeypatch.setenv("LAB_BIO_MODEL", "wave7_v5")
    monkeypatch.delenv("LAB_UNIVERSAL_V5_MODEL", raising=False)

    # Optics
    obs_o = inf.observer_for(ev.build_protocol("optics"))
    assert obs_o.keywords.get("optics_model") == "wave6_v5"
    cmd_o, _, msg_o = inf.build_inference_command(
        Path("python"), ["insert_pin"], "vid.mp4", tmp_path, optics_model="wave6_v5"
    )
    assert "Wave 6" in msg_o
    assert cmd_o[cmd_o.index("--universal-v5-dir") + 1] == str(inf.OPTICS_V5_DIR)
    res_o = ev.evaluate_experiment(
        ev.build_protocol("optics"),
        [{"id": "o1", "label": "insert_pin", "start": 1.0, "end": 5.0, "confidence": 0.9}],
        {"specialistModelId": "optics-v5-wave6-vjepa2", "specialistDir": "optics-v5-wave6", "decoder": "viterbi"},
    )
    assert "Wave 6" in (res_o["accuracyNote"] or "")

    # Chem 3
    for exp_id in ("redox", "organic", "precipitation"):
        obs_c = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_c.keywords.get("chem_model") == "wave7_v5"
        assert obs_c.keywords.get("chem_experiment") == exp_id
        cmd_c, _, msg_c = inf.build_inference_command(
            Path("python"), ["pour_transfer"], "vid.mp4", tmp_path, chem_model="wave7_v5", chem_experiment=exp_id
        )
        assert "Wave 7" in msg_c
        assert cmd_c[cmd_c.index("--universal-v5-dir") + 1] == str(inf.CHEM_V5_DIR)
        proto = ev.build_protocol(exp_id)
        lbl = proto["steps"][0]["acceptedLabels"][0]
        res_c = ev.evaluate_experiment(
            proto,
            [{"id": "o1", "label": lbl, "start": 1.0, "end": 5.0, "confidence": 0.9}],
            {"specialistModelId": "chem-v5-wave7-vjepa2", "specialistDir": "chem-v5-wave7", "decoder": "viterbi"},
        )
        assert "Wave 7" in (res_c["accuracyNote"] or "")

    # Bio 2
    for exp_id in ("enzyme", "cell"):
        obs_b = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_b.keywords.get("bio_model") == "wave7_v5"
        assert obs_b.keywords.get("bio_experiment") == exp_id
        cmd_b, _, msg_b = inf.build_inference_command(
            Path("python"), ["observe_result"], "vid.mp4", tmp_path, bio_model="wave7_v5", bio_experiment=exp_id
        )
        assert "Wave 7" in msg_b
        assert cmd_b[cmd_b.index("--universal-v5-dir") + 1] == str(inf.BIO_V5_DIR)
        proto = ev.build_protocol(exp_id)
        lbl = proto["steps"][0]["acceptedLabels"][0]
        res_b = ev.evaluate_experiment(
            proto,
            [{"id": "o1", "label": lbl, "start": 1.0, "end": 5.0, "confidence": 0.9}],
            {"specialistModelId": "bio-v5-wave7-vjepa2", "specialistDir": "bio-v5-wave7", "decoder": "viterbi"},
        )
        assert "Wave 7" in (res_b["accuracyNote"] or "")

    # Pure 19/19 unified mode (LAB_UNIVERSAL_V5_MODEL=all) still overrides Wave 6/7
    monkeypatch.setenv("LAB_UNIVERSAL_V5_MODEL", "all")
    for exp_id in ("optics", "redox", "organic", "precipitation", "enzyme", "cell"):
        obs_all = inf.observer_for(ev.build_protocol(exp_id))
        assert obs_all.keywords.get("universal_v5_model") == "all"
