"""Regression tests for product-level alignment:
1. Frontend experiment-config.ts keySteps strictly match backend _PROTOCOLS across all 19 presets.
2. settings.confidenceThreshold flows from /api/analyze/experiment into evaluate_experiment.
3. Custom-experiment internal HMAC auth headers reject missing, tampered, or expired signatures.
"""

from __future__ import annotations

from pathlib import Path
import re
from unittest.mock import Mock

from flask import Flask
import pytest

from analysis_tasks import AnalysisTaskStore
from custom_experiment_auth import sign_user_headers, verify_user_headers
from experiment_api import create_experiment_blueprint, run_protocol_analysis
from experiment_evaluation import _PROTOCOLS, build_protocol, evaluate_experiment


def _parse_frontend_preset_steps() -> dict[str, list[str]]:
    config_path = Path(__file__).resolve().parents[1] / "frontend" / "src" / "lib" / "experiment-config.ts"
    text = config_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"\{[^{}]*?id:\s*'([a-z0-9_]+)'[^{}]*?keySteps:\s*\[([^\]]+)\][^{}]*?\}",
        re.MULTILINE,
    )
    parsed: dict[str, list[str]] = {}
    for match in pattern.finditer(text):
        exp_id = match.group(1)
        if exp_id in {"physics", "chemistry", "biology"}:
            continue
        steps = re.findall(r"'([^']+)'", match.group(2))
        parsed[exp_id] = steps
    return parsed


def test_frontend_key_steps_strictly_match_backend_protocols():
    frontend_steps = _parse_frontend_preset_steps()
    backend_steps = {
        exp_id: [step["name"] for step in build_protocol(exp_id)["steps"]]
        for exp_id in _PROTOCOLS
    }
    assert set(frontend_steps.keys()) == set(backend_steps.keys())
    assert len(frontend_steps) == 19
    for exp_id, expected in backend_steps.items():
        assert frontend_steps[exp_id] == expected, f"Step mismatch for {exp_id}"


def test_confidence_threshold_propagates_from_experiment_api_to_evaluator(tmp_path):
    store = AnalysisTaskStore(tmp_path / "tasks.sqlite3")
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake")

    captured = {}

    def fake_runner(task_id, path, protocol):
        captured["protocol"] = protocol
        run_protocol_analysis(
            store,
            task_id,
            path,
            protocol,
            observer=lambda *_: {
                "observations": [
                    {
                        "id": "obs-1",
                        "label": "wire_connect",
                        "start": 0.0,
                        "end": 10.0,
                        "confidence": 0.55,
                    }
                ],
                "modelInfo": {"name": "test"},
            },
        )

    app = Flask(__name__)
    app.register_blueprint(create_experiment_blueprint(store, tmp_path, runner=fake_runner))
    client = app.test_client()

    # Invalid confidenceThreshold is rejected with 400.
    bad = client.post(
        "/api/analyze/experiment",
        json={"videoPath": str(video), "typeId": "electricity", "settings": {"confidenceThreshold": 0.95}},
    )
    assert bad.status_code == 400

    # Strict threshold (0.65) filters out 0.55 confidence evidence -> 0 points.
    strict_res = client.post(
        "/api/analyze/experiment",
        json={"videoPath": str(video), "typeId": "electricity", "settings": {"confidenceThreshold": 0.65}},
    )
    assert strict_res.status_code == 200
    strict_eval = evaluate_experiment(
        captured["protocol"],
        [{"id": "obs-1", "label": "wire_connect", "start": 0.0, "end": 10.0, "confidence": 0.55}],
    )
    assert strict_eval["minUsableConfidence"] == 0.65
    assert next(s for s in strict_eval["steps"] if s["id"] == "wire")["score"] == 0

    # Lenient threshold (0.40) accepts 0.55 confidence evidence -> graded non-zero score.
    lenient_proto = build_protocol("electricity")
    lenient_proto["minUsableConfidence"] = 0.40
    lenient_eval = evaluate_experiment(
        lenient_proto,
        [{"id": "obs-1", "label": "wire_connect", "start": 0.0, "end": 10.0, "confidence": 0.55}],
    )
    assert lenient_eval["minUsableConfidence"] == 0.40
    assert next(s for s in lenient_eval["steps"] if s["id"] == "wire")["score"] == 36


def test_custom_experiment_hmac_auth_headers():
    headers = sign_user_headers("u_alice", secret="unit-secret", now=1000)
    assert verify_user_headers(headers, secret="unit-secret", now=1050) == "u_alice"

    # Tampered user id must fail verification.
    tampered = {**headers, "X-Lab-User-Id": "u_bob"}
    assert verify_user_headers(tampered, secret="unit-secret", now=1050) is None

    # Expired timestamp must fail verification.
    assert verify_user_headers(headers, secret="unit-secret", now=2000) is None

    # Missing headers must fail verification.
    assert verify_user_headers({}, secret="unit-secret", now=1050) is None

    # Production environment fails closed when LAB_INTERNAL_AUTH_SECRET is missing.
    from custom_experiment_auth import resolve_auth_secret

    with pytest.raises(RuntimeError, match="LAB_INTERNAL_AUTH_SECRET"):
        resolve_auth_secret(env={"LAB_ENV": "production"})
