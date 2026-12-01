"""Conservative provenance/readiness checks; no media inference."""
from pathlib import Path

from codex_inventory_unseen import annotation_info, readiness, source_key, usage_status


def test_source_aliases_and_nearest_component_are_deterministic():
    assert source_key("datasets/alum/alum-03/source.mp4", {"alum-03"}) == "alum-03"
    assert source_key("BV13HmhBxELP/BV16Q7wzTEHB/source.mp4") == "BV16Q7wzTEHB"
    assert source_key("a/unknown.mp4") == "path:a/unknown.mp4"


def test_absence_or_document_reference_never_proves_unused():
    assert usage_status("x", set(), set(), set(), {}, {}).startswith("no_performance_evidence")
    assert usage_status("x", set(), set(), set(), {}, {"x": ["report.md"]}) == "performance_document_reference_unresolved"
    assert usage_status("x", set(), set(), {"x"}, {}, {}) == "used_tier1_or_control"


def test_unknown_teacher_and_timeline_block_gold():
    status, reasons = readiness("attested_unused", "clean_unseen", True, "yes", "unknown", "unknown")
    assert status == "not_ready" and "teacher_confirmation" in reasons and "alignment" in reasons
    assert readiness("attested_unused", "clean_unseen", True, "yes", "confirmed", "confirmed")[0] == "ready_teacher_gold"


def test_empty_csv_is_discovered_but_not_timed_annotation(tmp_path, monkeypatch):
    import codex_inventory_unseen as inventory

    monkeypatch.setattr(inventory, "ROOT", tmp_path)
    path = tmp_path / "action_segments.csv"
    path.write_text("start_s,end_s,step_label\n", encoding="utf-8")
    info = annotation_info([path])
    assert info["annotation_files_discovered"] == "action_segments.csv"
    assert info["valid_timed_action_rows"] == 0


def test_invalid_times_and_negative_labels_are_not_action_gold(tmp_path, monkeypatch):
    import codex_inventory_unseen as inventory

    monkeypatch.setattr(inventory, "ROOT", tmp_path)
    action = tmp_path / "action_segments.csv"
    action.write_text("start_s,end_s,step_label\nnan,3,weigh\n5,2,heat\n1,2,weigh\n", encoding="utf-8")
    negative = tmp_path / "non_action_segments.csv"
    negative.write_text("start_s,end_s,description\n0,1,background\n", encoding="utf-8")
    info = annotation_info([action, negative, Path(tmp_path / "missing.csv")])
    assert info["valid_timed_action_rows"] == 1
    assert info["valid_timed_negative_rows"] == 1
    assert info["invalid_annotation_rows"] == 2
