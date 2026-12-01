"""Read-only media/label readiness inventory; never run inference, training or tuning."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/codex_accuracy_prior_20261102/unseen_readiness_20261103"
AUDIT = ROOT / "output/unseen-video-audit-20261102-antigravity"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
TOKEN = re.compile(r"BV[0-9A-Za-z]{10}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
EXCLUSIONS = ["!**/.git/**", "!**/node_modules/**", "!.conda-yolo/**", "!.venv*/**",
              "!tools/mediapipe-venv/**", "!output/lab-scoring-system-20261103-antigravity/**"]
PASSIVE = ("unseen-video-audit-", "dataset-audit-", "data-quality-", "unseen_readiness_")
METRICS = {"accuracy", "correct", "macro_recall", "auto_score", "overallScore", "pred", "prediction", "predicted", "hit", "miss", "false"}
MEDIA_PATTERNS = [f"*.{extension}" for extension in (
    "mp4", "avi", "mov", "mkv", "webm", "m4v", "flv", "wmv", "mpeg", "mpg", "mts", "m2ts", "3gp", "3g2", "ogv")]
EXPECTED = {
    "physics_pendulum": "measure_length,measure_diameter,release_timing,observe_timing,write_record",
    "pendulum": "measure_length,measure_diameter,release_timing,observe_timing,write_record",
    "chemistry_titration": "drip_titrate,pour_transfer,stir_mix,read_instrument",
    "biology_microscope": "microscope_operate,observe_result,write_record",
    "biology_dna": "solid_handling,pour_transfer,filter,observe_result",
    "physics_refraction": "insert_pin,measure_length,read_instrument,write_record",
    "physics_specific_heat": "heat,read_instrument,stir_mix,write_record",
    "chemistry_synthesis": "weigh,stir_mix",
}
KNOWN_DUPLICATE_MEMBERS = {"BV13HmhBxELP", "BV1dHo6BUEQG", "BV1t54y1j7pr", "BV16Q7wzTEHB", "BV12c411S7Hw", "BV1WmUHYcEtt"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens(value: str) -> set[str]:
    return set(TOKEN.findall(value))


def source_key(value: str, aliases: set[str] | None = None) -> str:
    """Prefer the nearest path component; preserve non-BVID dataset aliases."""
    aliases = aliases or set()
    for part in reversed(Path(value).parts):
        if part in aliases:
            match = TOKEN.search(part)
            return match.group() if match else part
        match = TOKEN.search(part)
        if match:
            return match.group()
    return "path:" + value.replace("\\", "/")


def discover(patterns: list[str]) -> list[Path]:
    command = ["rg", "--files", "--hidden", "--no-ignore"]
    for pattern in patterns:
        command += ["--iglob", pattern]
    for pattern in EXCLUSIONS:
        command += ["-g", pattern]
    result = subprocess.run(command, cwd=ROOT, text=True, encoding="utf-8", capture_output=True, check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    return sorted({(ROOT / p).resolve() for p in result.stdout.splitlines() if p})


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def metric_object(value: object, depth: int = 0) -> bool:
    if not isinstance(value, dict) or depth > 3:
        return False
    return bool(METRICS.intersection(value)) or any(metric_object(v, depth + 1) for v in value.values())


def proven_metric_tokens(value: object) -> set[str]:
    result = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if tokens(str(key)) and metric_object(item):
                result.update(tokens(str(key)))
            if key in ("video", "video_id", "dataset", "dataset_id", "id", "video_path") and isinstance(item, str) and metric_object(value):
                result.update(tokens(item))
            if isinstance(item, (dict, list)):
                result.update(proven_metric_tokens(item))
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                result.update(proven_metric_tokens(item))
    return result


def performance_index(paths: list[Path]) -> tuple[dict, dict]:
    references, proven = defaultdict(list), defaultdict(list)
    for path in paths:
        name = path.name.lower()
        relative = rel(path)
        if any(part in relative for part in PASSIVE) or not any(k in name for k in ("report", "prediction", "result", "metric", "comparison", "evaluation")):
            continue
        if path.stat().st_size > 8_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (UnicodeError, OSError):
            continue
        for key in tokens(text):
            references[key].append(relative)
        if path.suffix.lower() == ".json":
            try:
                for key in proven_metric_tokens(json.loads(text)):
                    proven[key].append(relative)
            except (ValueError, RecursionError):
                continue
        elif path.suffix.lower() == ".csv":
            reader = csv.DictReader(text.splitlines())
            if METRICS.intersection(reader.fieldnames or []):
                for row in reader:
                    for key in tokens(" ".join(str(v) for v in row.values())):
                        proven[key].append(relative)
    return references, proven


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"native_fps": None, "native_frames": None, "duration_s": None, "can_sample_5fps": "unknown", "probe": "not_decodable"}
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(count) or count <= 0:
            return {"native_fps": None, "native_frames": None, "duration_s": None, "can_sample_5fps": "unknown", "probe": "invalid_metadata"}
        return {"native_fps": round(fps, 5), "native_frames": int(count), "duration_s": round(count / fps, 3),
                "can_sample_5fps": "yes" if fps >= 5 else "no", "probe": "container_metadata_only"}
    finally:
        cap.release()


def annotation_info(paths: list[Path]) -> dict:
    labels, found, errors = set(), [], []
    action_rows = negative_rows = invalid_rows = 0
    for path in paths:
        if not path.is_file():
            continue
        found.append(rel(path))
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    label = next((row.get(k) for k in ("step_label", "label", "action", "label_id", "description") if row.get(k)), None)
                    if label:
                        labels.add(label)
                    try:
                        start = float(row.get("start_s", row.get("start", "")))
                        end = float(row.get("end_s", row.get("end", "")))
                        valid = bool(label) and math.isfinite(start) and math.isfinite(end) and 0 <= start < end
                    except (ValueError, TypeError):
                        valid = False
                    if valid and path.name == "action_segments.csv":
                        action_rows += 1
                    elif valid and path.name == "non_action_segments.csv":
                        negative_rows += 1
                    else:
                        invalid_rows += 1
        except (UnicodeError, OSError, csv.Error):
            errors.append(rel(path))
    return {"annotation_files_discovered": " | ".join(found), "annotation_labels_raw": " | ".join(sorted(labels)),
            "valid_timed_action_rows": action_rows, "valid_timed_negative_rows": negative_rows,
            "invalid_annotation_rows": invalid_rows, "annotation_parse_errors": " | ".join(errors)}


def usage_status(key: str, train: set, heldout: set, tier_used: set, proven: dict, references: dict) -> str:
    if key in heldout:
        return "used_22_heldout"
    if key in train:
        return "used_training_development"
    if key in tier_used:
        return "used_tier1_or_control"
    if key in proven:
        return "metric_entry_found"
    if key in references:
        return "performance_document_reference_unresolved"
    return "no_performance_evidence_found_not_proof_unused"


def readiness(usage: str, source: str, annotation: bool, fps: str, teacher: str, alignment: str) -> tuple[str, str]:
    reasons = []
    if usage.startswith("used_") or usage == "metric_entry_found":
        reasons.append("already_used")
    elif usage != "attested_unused":
        reasons.append("unused_history_not_attested")
    if source not in ("clean_unseen", "clean_unseen_independent"):
        reasons.append("source_independence_not_established")
    if not annotation:
        reasons.append("missing_action_time_labels")
    if fps != "yes":
        reasons.append("5fps_not_compatible_or_unverified")
    if teacher != "confirmed":
        reasons.append("teacher_confirmation_missing_or_unknown")
    if alignment != "confirmed":
        reasons.append("label_timeline_alignment_not_confirmed")
    return ("ready_teacher_gold" if not reasons else "not_ready"), ";".join(reasons)


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def teacher_evidence(aliases: set[str]) -> tuple[dict, list]:
    """Reuse explicit annotation provenance; never equate 'reviewed' with teacher gold."""
    status, evidence = {}, []
    paths = [ROOT / "ml/annotations" / name for name in (
        "public-videos-20261031.json", "universal-actions-20261031.json", "real-lab-20261026.json")]
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        review = data.get("annotation_review", {})
        explicitly_not = "未经教师确认" in data.get("review", "") or review.get("teacher_verified") is False
        videos = data.get("videos", {})
        names = list(videos) if isinstance(videos, dict) else [v["id"] for v in videos]
        if explicitly_not:
            for name in names:
                status[source_key(name, aliases)] = "explicitly_not_confirmed"
        evidence.append({"path": rel(path), "sha256": sha(path), "review": data.get("review", review),
                         "status": "explicitly_not_confirmed" if explicitly_not else "unknown"})
    return status, evidence


def write_collection_plan(output: Path, frozen: list[dict], media_rows: list[dict], ready: int = 0) -> None:
    media = {row["path"]: row for row in media_rows}
    priority = []
    for row in frozen:
        if not row["tier"].startswith("Tier_3"):
            continue
        native = media.get(row["frames_dir"], {})
        priority.append({"video_id": row["bvid"], "experiment": row["experiment"], "source_path": row["frames_dir"],
                         "native_fps": native.get("native_fps"), "duration_s": native.get("duration_s"),
                         "can_sample_5fps": native.get("can_sample_5fps", "unknown"),
                         "expected_actions_not_verified": EXPECTED.get(row["experiment"], "unknown"),
                         "temporal_labels": "pending", "teacher_confirmation": "pending",
                         "unused_history_attestation": "pending", "camera_operator_metadata": "pending"})
    write_csv(output / "teacher_priority10.csv", priority)
    (output / "action_labels_template.csv").write_text(
        "video_id,source_id,start_s,end_s,action,label_status,visibility,teacher_id,confirmed_at,label_version,source_sha256,segment_origin_s\n", encoding="utf-8-sig")
    (output / "step_truth_template.csv").write_text(
        "video_id,protocol_id,step_id,truth_present,completion_quality,score,max_score,visibility,teacher_id,confirmed_at,label_version\n", encoding="utf-8-sig")
    groups = {
        "pendulum": {"existing": [], "additional": 3},
        "titration_redox": {"existing": ["BV1NLqpBwE2E"], "additional": 2},
        "weigh_stir_filter": {"existing": [], "additional": 3},
        "microscope": {"existing": ["BV1dz411e7q5"], "additional": 2},
        "dna": {"existing": ["BV1NkkVBnET9", "BV1AY411e7Ui", "BV1Ev4y1J7nC"], "additional": 0},
        "refraction": {"existing": ["BV1eV411z7Qi", "BV1dZR2BhEyD", "BV1YJ411B7W8"], "additional": 0},
        "heat_specific_heat": {"existing": ["BV1ZX4y1e7HR"], "additional": 2},
        "electricity": {"existing": [], "additional": 3},
    }
    plan = {"stage_a": {"videos": 10, "new_shoots_if_existing_sources_pass_review": 0,
                         "pending_video_ids": [r["video_id"] for r in priority],
                         "initial_action_interval_budget": [80, 120], "approximate_step_item_budget": 50},
            "stage_b": {"pilot_videos": 24, "groups": groups, "sources_per_group": 3,
                         "existing_raw_provisionally_usable": 9, "additional_sources": 15,
                         "initial_action_interval_budget": [192, 288], "approximate_step_item_budget": 120},
            "limits": ["Budgets assume8-12intervals and5steps pervideo, not fabricated truths or a cap on real transitions",
                       "24is an operational pilot target, not power assurance for1.82pp or full26class coverage"],
            "rules": ["Teacher labels without viewing either model prediction", "Unknown portions remain unknown, never background or0score",
                      "Record teacher identity,date,version,source SHA256 andcrop origin",
                      "Verify content/author clustering and video-frame-label time alignment before freezing",
                      "Freeze model,config,data,metrics before a single paired evaluation; never tune on new test"],
            "not_started": True}
    decision = {"fresh_gold_units_established": ready, "comparison_run": False,
                "v3_top1": None, "fusion058_top1": None, "macro_recall_change": None,
                "video_cluster_bootstrap_ci": None, "sign_flip_p": None,
                "reason": "No verifiably unused teacher-confirmed aligned multiclass test set established",
                "next_input": "Teacher-approved temporal labels/source attestations for existing10reserves, or new source videos for24video pilot",
                "defaults_changed": False}
    for name, payload in (("collection_plan.json", plan), ("evaluation_decision.json", decision)):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    configs = [ROOT / "ml/config/action-model-default.json", ROOT / "ml/config/postprocess-default.json"]
    before = {rel(p): sha(p) for p in configs}
    with (AUDIT / "UNSEEN_VIDEOS.csv").open(encoding="utf-8-sig", newline="") as stream:
        reserve = list(csv.DictReader(stream))
    frozen = json.loads((AUDIT / "FROZEN_UNSEEN_EVAL_MANIFEST.json").read_text(encoding="utf-8"))["records"]
    frozen_by_key = {r["bvid"]: r for r in frozen}
    with SPLIT.open(encoding="utf-8-sig") as stream:
        split = list(csv.DictReader(stream))
    train = {k for r in split if r["split"] == "train" for k in (*tokens(r["video_id"] + " " + r["source"]), r["video_id"], r["source"])}
    heldout = {k for r in split if r["split"] == "heldout" for k in (*tokens(r["video_id"] + " " + r["source"]), r["video_id"], r["source"])}
    aliases = train | heldout
    teacher_status, teacher_sources = teacher_evidence(aliases)
    tier_report = ROOT / "output/tier1-blind-20261103-claude/report.json"
    tier_keys = json.loads(tier_report.read_text(encoding="utf-8"))["segments"].keys()
    tier_used = {k for value in tier_keys for k in tokens(value)}
    media = discover(MEDIA_PATTERNS)
    text_paths = discover(["*.json", "*.csv", "*.md", "*.txt"])
    references, proven = performance_index(text_paths)
    reserve_by_key = defaultdict(list)
    for row in reserve:
        key = source_key(row["bvid_or_uuid"], aliases)
        reserve_by_key[key].append(row)
    print("Media", len(media), "prior reserve rows", len(reserve), flush=True)
    metadata, media_rows = {}, []
    for i, path in enumerate(media):
        relative = rel(path)
        key = source_key(relative, aliases)
        info = probe(path)
        metadata[relative] = info
        known = reserve_by_key.get(key, [])
        canonical = frozen_by_key.get(key, {})
        label_paths = []
        for parent in list(path.parents)[:4]:
            if parent == ROOT or ROOT not in parent.parents:
                break
            label_paths += [parent / "action_segments.csv", parent / "non_action_segments.csv"]
        annotation = annotation_info(list(dict.fromkeys(label_paths)))
        source = canonical.get("source_status") or (known[0]["source_overlap_status"] if known else "unknown")
        source = "known_content_duplicate" if key in KNOWN_DUPLICATE_MEMBERS else source
        usage = usage_status(key, train, heldout, tier_used, proven, references)
        teacher = teacher_status.get(key, "unknown_no_attestation_found")
        status, reasons = readiness(usage, source, annotation["valid_timed_action_rows"] > 0, info["can_sample_5fps"], teacher, "unverified_media_variant")
        derived = any(s in relative.lower() for s in ("preview", "skeleton", "fixture", "smoke", "probe", "render", "zoom", "rotate", "flip"))
        media_rows.append({"path": relative, "source_key": key, "bytes": path.stat().st_size, **info,
                           "in_22_heldout": key in heldout, "usage": usage, "derived_or_fixture_hint": derived,
                           "source_status_inherited": source, "uploader_inherited": canonical.get("uploader") or (known[0]["uploader_or_source"] if known else "unknown"),
                           "apparatus_inherited": canonical.get("apparatus", "unknown_not_recorded"),
                           **annotation, "known_duplicate_cluster_member": key in KNOWN_DUPLICATE_MEMBERS,
                           "annotation_alignment": "unverified_media_variant", "teacher_confirmation": teacher,
                           "expected_actions_not_verified": EXPECTED.get(canonical.get("experiment", ""), "unknown"),
                           "performance_evidence": " | ".join(sorted(set(proven.get(key, [])))[:5]),
                           "document_references_not_usage_proof": " | ".join(sorted(set(references.get(key, [])))[:5]),
                           "readiness": status, "blocking_reasons": reasons})
        if (i + 1) % 100 == 0:
            print("Metadata probed", i + 1, flush=True)
    reserve_rows = []
    for row in reserve:
        key = source_key(row["bvid_or_uuid"], aliases)
        canonical = frozen_by_key.get(key, {})
        path = ROOT / row["file_path"]
        candidate_labels = [path / "action_segments.csv", path / "non_action_segments.csv"] if path.is_dir() else []
        if canonical.get("annotation_file"):
            candidate_labels.append(ROOT / canonical["annotation_file"])
        annotation = annotation_info(list(dict.fromkeys(candidate_labels)))
        fps = canonical.get("fps")
        fps_source = "inherited_frozen_manifest" if fps is not None else "unknown"
        if rel(path) in metadata:
            fps = metadata[rel(path)]["native_fps"]
            fps_source = "container_metadata"
        elif "4fps" in row["format"]:
            fps, fps_source = 4, "inherited_prior_audit"
        elif "frames_5fps" in row["format"] or (path / "frames_5fps").is_dir():
            fps, fps_source = 5, "directory_declared_sampling_rate"
        compatible = "yes" if fps and fps >= 5 else "no" if fps else "unknown"
        usage = usage_status(key, train, heldout, tier_used, proven, references)
        source = "known_content_duplicate" if key in KNOWN_DUPLICATE_MEMBERS else row["source_overlap_status"]
        teacher = teacher_status.get(key, "unknown_no_attestation_found")
        status, reasons = readiness(usage, source, annotation["valid_timed_action_rows"] > 0, compatible, teacher, "unverified")
        reserve_rows.append({**row, "physical_exists_now": path.exists(), "fps": fps, "fps_basis": fps_source,
                             "can_sample_5fps": compatible, "usage_now": usage, "teacher_confirmation": teacher,
                             **annotation, "known_duplicate_cluster_member": key in KNOWN_DUPLICATE_MEMBERS,
                             "apparatus_inherited": canonical.get("apparatus", "unknown_not_recorded"),
                             "expected_actions_not_verified": EXPECTED.get(row["experiment_type"], "unknown"),
                             "performance_evidence": " | ".join(sorted(set(proven.get(key, [])))[:5]),
                             "readiness_now": status, "blocking_reasons": reasons})
    # Frame-only datasets are inventoried separately; standard naming is an explicit scope limit.
    frame_dirs = sorted({p.parent for p in discover(["frame_000000.jpg", "frame_000001.jpg", "frame_000000.png", "frame_000001.png"])})
    frame_rows = []
    for directory in frame_dirs:
        key = source_key(rel(directory), aliases)
        known = reserve_by_key.get(key, [])
        canonical = frozen_by_key.get(key, {})
        annotation = annotation_info([directory.parent / "action_segments.csv", directory.parent / "non_action_segments.csv"])
        source = canonical.get("source_status") or (known[0]["source_overlap_status"] if known else "unknown")
        source = "known_content_duplicate" if key in KNOWN_DUPLICATE_MEMBERS else source
        usage = usage_status(key, train, heldout, tier_used, proven, references)
        teacher = teacher_status.get(key, "unknown_no_attestation_found")
        declared = directory.name == "frames_5fps"
        status, reasons = readiness(usage, source, annotation["valid_timed_action_rows"] > 0, "yes" if declared else "unknown", teacher, "unverified")
        frame_rows.append({"frames_dir": rel(directory), "source_key": key,
                           "frame_count": len(list(directory.glob("frame_*.jpg"))) + len(list(directory.glob("frame_*.png"))),
                           "fps": 5 if declared else None, "fps_basis": "directory_declared_5fps" if declared else "unknown",
                           "usage": usage, "in_22_heldout": key in heldout, "source_status_inherited": source,
                           "teacher_confirmation": teacher, **annotation,
                           "readiness": status, "blocking_reasons": reasons})
    after = {rel(p): sha(p) for p in configs}
    write_csv(args.output / "media_inventory.csv", media_rows)
    write_csv(args.output / "reserve_readiness.csv", reserve_rows)
    write_csv(args.output / "frame_inventory.csv", frame_rows)
    write_csv(args.output / "priority10_existing_reserves.csv", [r for r in frozen if r["tier"].startswith("Tier_3")])
    summary = {"scope": "All discoverable local media paths excluding environments/.git/node_modules and Antigravity's isolated repo/output",
               "physical_media_files": len(media_rows), "physical_media_source_keys": len({r["source_key"] for r in media_rows}),
               "standard_frame_directories": len(frame_rows), "frame_usage_counts": dict(Counter(r["usage"] for r in frame_rows)),
               "prior_reserve_records": len(reserve_rows), "prior_audit_conclusions_reused": True,
               "media_usage_counts": dict(Counter(r["usage"] for r in media_rows)),
               "reserve_usage_counts": dict(Counter(r["usage_now"] for r in reserve_rows)),
               "reserve_original_readiness": dict(Counter(r["benchmark_usability"] for r in reserve_rows)),
               "reserve_fps_compatibility": dict(Counter(r["can_sample_5fps"] for r in reserve_rows)),
               "teacher_gold_ready": sum(r["readiness_now"] == "ready_teacher_gold" for r in reserve_rows),
               "teacher_provenance_sources": teacher_sources,
               "media_teacher_gold_ready": sum(r["readiness"] == "ready_teacher_gold" for r in media_rows),
               "frame_teacher_gold_ready": sum(r["readiness"] == "ready_teacher_gold" for r in frame_rows),
               "new_blind_evaluation_run": False, "reason": "No teacher-attested, source/time-aligned and verifiably unused multi-class test set established",
               "config_hashes_before": before, "config_hashes_after": after, "configs_unchanged": before == after,
               "source_input_hashes": {rel(p): sha(p) for p in (AUDIT / "UNSEEN_VIDEOS.csv", AUDIT / "FROZEN_UNSEEN_EVAL_MANIFEST.json", SPLIT, tier_report)},
               "cautions": ["Absence of found references never proves unused", "Inventory mentions are not prediction/tuning evidence",
                            "Physical files/crops/renders are not independent videos", "Unknown teacher confirmation is not proof nobody reviewed a clip",
                            "Expected actions are plans inferred from experiment domain, not verified visible class coverage",
                            "Canonical CSV timelines are not automatically valid for every same-source crop or preview"]}
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    write_collection_plan(args.output, frozen, media_rows, summary["teacher_gold_ready"])
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
