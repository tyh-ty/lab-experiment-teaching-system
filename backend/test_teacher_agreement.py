"""Unit tests for tools/eval_teacher_agreement.py (SQLite teacher review κ/MAE dashboard)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "backend", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analysis_tasks as tasks_mod
import eval_teacher_agreement as agreement


def _make_eval(exp_id: str, scores: list[tuple[str, int | None, int, str]], overall: int | None) -> dict:
    return {
        "protocolId": exp_id,
        "experimentName": exp_id,
        "overallScore": overall,
        "steps": [
            {"id": sid, "name": sid, "score": sc, "maxScore": mx, "status": st}
            for sid, sc, mx, st in scores
        ],
    }


def test_sqlite_teacher_agreement_computes_kappa_mae_and_buckets(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.db"
    store = tasks_mod.AnalysisTaskStore(db_path)

    # Task 1: exact match on both steps (100 vs 100) + 1 teacher_confirm step skipped from auto kappa
    auto1 = _make_eval("electricity", [("wire", 40, 40, "auto_scored"), ("adjust", 20, 20, "auto_scored"), ("read", None, 40, "teacher_confirm")], 100)
    tchr1 = _make_eval("electricity", [("wire", 40, 40, "reviewed"), ("adjust", 20, 20, "reviewed"), ("read", 40, 40, "reviewed")], 100)
    store.create("t1", video_path="v1.mp4")
    store.update("t1", status="completed", progress=100, result={"experimentEvaluation": auto1})
    store.save_review("t1", tchr1, expected_revision=0)

    # Task 2: false_credit on adjust (auto 20 vs teacher 0), exact match on wire (0 vs 0)
    auto2 = _make_eval("electricity", [("wire", 0, 40, "auto_scored"), ("adjust", 20, 20, "auto_scored")], 33)
    tchr2 = _make_eval("electricity", [("wire", 0, 40, "reviewed"), ("adjust", 0, 20, "reviewed")], 0)
    store.create("t2", video_path="v2.mp4")
    store.update("t2", status="completed", progress=100, result={"experimentEvaluation": auto2})
    store.save_review("t2", tchr2, expected_revision=0)

    pairs = agreement.load_pairs_from_sqlite(db_path)
    assert len(pairs) == 2

    rep = agreement.evaluate_pairs(pairs, min_tasks_for_gate=2, kappa_gate=0.40, mae_gate=20.0)
    elec = rep["by_experiment"]["electricity"]
    assert elec["n_tasks"] == 2
    assert elec["n_steps_paired"] == 4
    assert elec["teacher_confirm_steps"] == 1
    assert elec["overall_score_mae"] == 16.5
    assert elec["overall_score_bias"] == 16.5
    assert elec["error_buckets"] == {"false_credit": 1, "false_zero": 0, "partial_drift": 0}
    assert elec["step_kappa_3tier"] == 0.5
    assert elec["gate_status"] == "READY_AUTO"

    md = agreement.render_markdown(rep)
    assert "`electricity`" in md and "READY_AUTO" in md


def test_registry_covers_all_19_experiments_with_governance_fields() -> None:
    import experiment_evaluation as ev

    reg = json.loads((ROOT / "backend/models/actions/registry.json").read_text(encoding="utf-8"))
    all_exps = set(ev._PROTOCOLS.keys())
    assert set(reg.keys()) == all_exps
    for exp_id, entry in reg.items():
        assert entry["tier"] in ("tier1_auto", "tier1_candidate", "tier2_assisted"), exp_id
        assert entry["active_model"], exp_id
        assert entry["rollback_model"], exp_id
        assert entry["teacher_kappa_threshold"] > 0, exp_id
    # Backward compatibility for existing mechanics consumer
    assert reg["mechanics"]["directory"] == "actions/mechanics"


def test_interrupted_task_recovery_watchdog_requeues_readable_videos(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.db"
    store = tasks_mod.AnalysisTaskStore(db_path)
    existing_video = tmp_path / "lesson1.mp4"
    existing_video.write_bytes(b"fake-mp4")
    missing_video = tmp_path / "deleted.mp4"

    store.create("t_ok", video_path=str(existing_video))
    store.create("t_gone", video_path=str(missing_video))
    store.interrupt_incomplete()

    rec = store.find_recoverable_interrupted()
    assert [r["taskId"] for r in rec] == ["t_ok"]

    assert store.requeue_interrupted("t_ok") is True
    assert store.get("t_ok")["status"] == "pending"
    assert store.requeue_interrupted("t_ok") is False  # no longer interrupted
