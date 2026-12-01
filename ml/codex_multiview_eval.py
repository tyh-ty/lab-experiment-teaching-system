"""Independent paired evaluation of synchronized multi-camera action predictions.

Input: {classes: [action_id], rows: [{recording_id, source_id (optional),
event_id, time, truth (nullable), baseline, candidate, accepted, split}]}.
One row is one shared timestamp, AFTER camera fusion. Never count cameras as
independent examples. Source IDs must identify original recordings/reuploads.
Unknown predictions count as errors; unlabeled intervals are excluded, not BG.
This tool evaluates supplied predictions, and does not train/select any model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def _metrics(rows, key, classes):
    correct = [r[key] == r["truth"] for r in rows]
    accepted = [r.get("accepted", False) if key == "candidate"
                else r.get("baseline_accepted", r[key] != "unknown") for r in rows]
    recalls = {c: _mean(r[key] == c for r in rows if r["truth"] == c) for c in classes}
    return {"accuracy": _mean(correct), "correct": sum(correct), "total": len(rows),
            "coverage": _mean(accepted),
            "accepted_accuracy": _mean(c for c, a in zip(correct, accepted) if a),
            "supported_macro_recall": _mean(v for v in recalls.values() if v is not None),
            "recall_by_class": recalls}


def evaluate(payload):
    classes = payload["classes"]
    if (not isinstance(classes, list) or not classes
            or any(not isinstance(c, str) or not c or c == "unknown" for c in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError("classes must contain unique nonempty action IDs, excluding unknown")
    rows = payload["rows"]
    if not isinstance(rows, list):
        raise TypeError("rows must be a list")
    assignments, seen, recording_sources = {}, set(), {}
    valid_labels = set(classes) | {"unknown"}
    for r in rows:
        for field in ("recording_id", "event_id", "split"):
            if not isinstance(r[field], str) or not r[field]:
                raise ValueError(f"Invalid {field}")
        if r["split"] not in {"train", "dev", "test"}:
            raise ValueError("Invalid split")
        if isinstance(r["time"], bool) or not isinstance(r["time"], (int, float)) or not math.isfinite(r["time"]) or r["time"] < 0:
            raise ValueError("time must be finite nonnegative seconds")
        if r["truth"] is not None and r["truth"] not in classes:
            raise ValueError("truth must be a declared class or null")
        for key in ("baseline", "candidate"):
            if r[key] not in valid_labels:
                raise ValueError(f"Unknown {key} label: {r[key]}")
        if not isinstance(r["accepted"], bool):
            raise TypeError("accepted must be boolean")
        if "baseline_accepted" in r and not isinstance(r["baseline_accepted"], bool):
            raise TypeError("baseline_accepted must be boolean")
        if r["candidate"] == "unknown" and r["accepted"]:
            raise ValueError("An unknown prediction cannot be accepted")
        if r["baseline"] == "unknown" and r.get("baseline_accepted", False):
            raise ValueError("An unknown baseline cannot be accepted")
        source = r.get("source_id", r["recording_id"])
        if not isinstance(source, str) or not source:
            raise ValueError("Invalid source_id")
        if r["recording_id"] in recording_sources and recording_sources[r["recording_id"]] != source:
            raise ValueError("A recording cannot have inconsistent source_id values")
        recording_sources[r["recording_id"]] = source
        for key in (("recording", r["recording_id"]), ("source", source)):
            if key in assignments and assignments[key] != r["split"]:
                raise ValueError(f"{key} crosses splits")
            assignments[key] = r["split"]
        unique = (r["recording_id"], float(r["time"]))
        if unique in seen:
            raise ValueError(f"Duplicate fused timestamp: {unique}")
        seen.add(unique)
    result = {"schema": "paired-multiview-eval-v1", "classes": classes,
              "label_status": payload.get("label_status", "unspecified"),
              "adoption": "Research evaluation only; no automatic deployment decision",
              "limitations": ["Source identities are asserted by input, not proved by this evaluator.",
                              "Accuracy depends on supplied truth; AI weak labels are not teacher gold.",
                              "Single-view baseline and fusion must use identical timestamps and labels."]}
    if any("source_id" not in r for r in rows):
        result["limitations"].append("Missing source_id falls back to recording_id; reuploads may remain undetected.")
    for split in ("train", "dev", "test"):
        subset = [r for r in rows if r["split"] == split]
        labeled = [r for r in subset if r["truth"] is not None]
        groups, sources, events = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in labeled:
            groups[r["recording_id"]].append(r)
            sources[r.get("source_id", r["recording_id"])].append(r)
            events[(r["recording_id"], r["event_id"])].append(r)
        baseline = _metrics(labeled, "baseline", classes)
        candidate = _metrics(labeled, "candidate", classes)
        per_recording = {g: {key: _metrics(rs, key, classes)["accuracy"]
                            for key in ("baseline", "candidate")} for g, rs in groups.items()}
        deltas = [_mean((r["candidate"] == r["truth"]) - (r["baseline"] == r["truth"]) for r in rs)
                  for rs in sources.values()]
        ci = None
        if len(deltas) >= 2:
            rng = random.Random(20261107)
            draws = sorted(_mean(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
            ci = [draws[124], draws[4874]]
        result[split] = {
            "labeled_rows": len(labeled), "unlabeled_rows": len(subset) - len(labeled),
            "independent_recordings": len(groups), "source_groups": len(sources),
            "events": len(events), "baseline": baseline, "candidate": candidate,
            "accuracy_delta": candidate["accuracy"] - baseline["accuracy"] if labeled else None,
            "group_macro_candidate_accuracy": _mean(g["candidate"] for g in per_recording.values()),
            "group_macro_baseline_accuracy": _mean(g["baseline"] for g in per_recording.values()),
            "source_macro_accuracy_delta": _mean(deltas), "source_bootstrap_delta_ci95": ci,
            "per_recording": per_recording,
            "per_event": [{"recording_id": rec, "event_id": event,
                           "baseline": _metrics(rs, "baseline", classes)["accuracy"],
                           "candidate": _metrics(rs, "candidate", classes)["accuracy"]}
                          for (rec, event), rs in events.items()],
            "small_sample": len(sources) < 5,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.predictions.read_bytes()
    report = evaluate(json.loads(raw.decode("utf-8-sig")))
    report["input_sha256"] = hashlib.sha256(raw).hexdigest()
    report["input_path"] = str(args.predictions.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "test": report["test"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
