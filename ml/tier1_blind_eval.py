"""One-shot blind evaluation of the feature-based candidates on the sealed Tier-1 pendulum videos.

Subcommands (run in this order, each once):
  rgb       compute v3 RGB backbone features for the Tier-1 videos into this run's own cache
  freeze    write candidates.json (write-once): UTC time, SHA-256 of every input, candidates, metrics, rule
  evaluate  verify every hash, then score all candidates once and write report.json / report.txt (write-once)

Candidates (heads as trained, nothing fitted on Tier-1): v3 reference, dino+dinohand (CV arm),
v3+DINO blends 0.50 / 0.58 and the three-way v3+DINO+V-JEPA, exactly as ml/evaluate_vjepa2_tiers.py
builds them. Legacy post-processing (5 / 0.5 / 2.0) for step scoring.
Truth: official read_segments(step_label, legacy) -> LABELS -> PENDULUM_TO_ACTION; windows on the
served 0.5 s grid outside every segment are -1 and excluded. Nothing here writes outside OUT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

OUT = ROOT / "output/tier1-blind-20261103-claude"
FEATURES = OUT / "features"
CANDIDATES = OUT / "candidates.json"
DATA = ROOT / "datasets/simple-pendulum"
TIER1 = ["BV1cE411p74f-online-validation", "BV1nq4y1U7VZ-online-review", "BV1BP4y1Z7Lt-online-train"]
STRICT = TIER1[:2]
FLAGGED = {"BV1BP4y1Z7Lt-online-train": "folder named -online-train; listed as extra training in ml/train_action_boundary_model_v4.py "
                                         "(boundary model, not v3/DINO). Not in any v3/DINO/V-JEPA training manifest."}
CONTROL = ["BV1Na4y1i7MT-online-review"]
REFERENCE = ["BV1Bx4y1r7dk-independent", "BV1xp421S7U5-independent", "BV1e8411P7Tf-independent-round5",
             "BV1No4y1x7Sj-independent-round7"]
PENDULUM6 = ["handle_equipment", "measure_length", "measure_diameter", "release_timing", "observe_timing", "write_record"]
TICKS_PER_SECOND = 10  # evaluate_universal_steps.truth_seconds counts labels at 10 per second
LEGACY = {"smoothing_windows": 5, "minimum_confidence": 0.5, "minimum_segment_seconds": 2.0}
HELDOUT_CLAIMS = ROOT / "output/vjepa2-eval-20261102-claude/report.json"
SCRIPTS = ["ml/tier1_blind_eval.py", "ml/evaluate_vjepa2_tiers.py", "ml/train_dinov2_context_model.py",
           "ml/train_vjepa2_context_model.py", "ml/train_hand_context_model.py", "ml/calibrate_hand_context_model.py",
           "ml/predict_universal_video.py", "ml/postprocess_defaults.py", "ml/config/postprocess-default.json",
           "ml/evaluate_universal_steps.py", "ml/audit_v3_dino_blend.py", "ml/train_universal_semantic_model.py",
           "ml/train_pendulum_action_model.py", "ml/train_temporal_segmentation.py", "ml/improve_pendulum_action_model.py",
           "ml/extract_dinov2_features.py", "ml/extract_vjepa2_features.py", "ml/extract_hand_boxes.py",
           "ml/extract_hand_features.py", "ml/tier1_capped.py", "backend/experiment_evaluation.py",
           "ml/annotations/public-videos-20261031.json", "ml/annotations/universal-actions-20261031.json",
           "ml/annotations/real-lab-20261026.json", "ml/benchmarks/simple-pendulum-v1.json",
           "ml/benchmarks/simple-pendulum-model1-training-v4-round11.json",
           "output/vjepa2-eval-20261102-claude/report.json"]
MODEL_DIRS = ["output/universal-semantic-20261031-v3", "output/dinov2-20261102/candidate", "output/vjepa2-20261102/model",
              "output/vjepa2-20261102/features"]
CANDIDATE_SPECS = {
    "v3_reference": {"weights": {"v3": 1.0}, "sharpen": None, "role": "reference only (live head), not a new claim"},
    "dino_cv": {"weights": {"dino": 0.5, "dinohand": 0.5}, "sharpen": 0.9, "role": "training-source CV selected arm"},
    "E_blend_0.50": {"weights": {"v3": 0.5, "dino": 0.25, "dinohand": 0.25}, "sharpen": 0.9, "role": "candidate"},
    "F_blend_0.58": {"weights": {"v3": 0.42, "dino": 0.29, "dinohand": 0.29}, "sharpen": 0.9, "role": "candidate"},
    "G_v3_dino_vjepa": {"weights": {"v3": 1 / 3, "dino": 1 / 6, "dinohand": 1 / 6, "vjepa": 1 / 3}, "sharpen": 0.9,
                        "role": "candidate; V-JEPA members refit with fit_arm(train, seeds SEED+0..4) exactly as evaluate_vjepa2_tiers"},
}
TIER_KEYS = {"v3_reference": "v3", "dino_cv": "dino", "E_blend_0.50": "blend_0.50", "F_blend_0.58": "blend_0.58",
             "G_v3_dino_vjepa": "v3_dino_vjepa"}


# ---------- hashing ----------

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_files() -> list[Path]:
    files = [ROOT / s for s in SCRIPTS]
    for directory in MODEL_DIRS:
        files += sorted(p for p in (ROOT / directory).iterdir() if p.is_file())
    files += sorted(p for p in FEATURES.rglob("*") if p.is_file())
    for name in TIER1 + CONTROL:
        files.append(DATA / name / "action_segments.csv")
    return files


def hash_inputs(files: list[Path]) -> dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}


def verify_hashes(recorded: dict[str, str], root: Path = ROOT) -> None:
    """Refuse to run when any frozen input changed or vanished."""
    problems = []
    for relative, expected in recorded.items():
        path = root / relative
        if not path.is_file():
            problems.append(f"missing {relative}")
        elif sha256(path) != expected:
            problems.append(f"changed {relative}")
    if problems:
        raise RuntimeError("frozen inputs differ: " + "; ".join(problems[:20]))


# ---------- metrics (pure) ----------

def window_metrics(y: np.ndarray, predicted: np.ndarray, classes: list[int], names: list[str]) -> dict:
    keep = y >= 0
    y, predicted = y[keep], predicted[keep]
    per_class = {}
    for index, name in zip(classes, names, strict=True):
        truth, picked = y == index, predicted == index
        per_class[name] = {"windows": int(truth.sum()), "predicted": int(picked.sum()),
                           "recall": float((picked & truth).sum() / truth.sum()) if truth.any() else None,
                           "precision": float((picked & truth).sum() / picked.sum()) if picked.any() else None}
    present = [v["recall"] for v in per_class.values() if v["recall"] is not None]
    return {"windows": int(len(y)), "correct": int((predicted == y).sum()),
            "accuracy": float((predicted == y).mean()) if len(y) else None,
            "macro_recall": float(np.mean(present)) if present else None, "per_class": per_class}


def step_summary(rows: list[dict]) -> dict:
    steps = [s for row in rows for s in row["steps"]]
    hit = sum(s["truth"] and s["detected"] for s in steps)
    miss = sum(s["truth"] and not s["detected"] for s in steps)
    false = sum(s["detected"] and not s["truth"] for s in steps)
    reject = sum(not s["truth"] and not s["detected"] for s in steps)
    rates = [r for r in (hit / (hit + miss) if hit + miss else None, reject / (reject + false) if reject + false else None)
             if r is not None]
    gaps = [abs(r["auto_score"] - r["label_score"]) for r in rows if r["auto_score"] is not None and r["label_score"] is not None]
    return {"steps": len(steps), "agree": hit + reject, "step_agreement": (hit + reject) / len(steps) if steps else None,
            "hit": hit, "miss": miss, "false": false, "reject": reject,
            "balanced_accuracy": float(np.mean(rates)) if rates else None,
            "mean_score_gap": float(np.mean(gaps)) if gaps else None}


def truth_on_grid(times: np.ndarray, segments: list[tuple[float, float, int]]) -> np.ndarray:
    labels = np.full(len(times), -1, np.int64)
    for start, end, action in segments:
        labels[(times >= start) & (times < end)] = action
    return labels


def truth_ticks(segments: list[tuple[float, float, int]]) -> np.ndarray:
    ticks = [action for start, end, action in segments
             for _ in range(round(start * TICKS_PER_SECOND), round(end * TICKS_PER_SECOND))]
    return np.asarray(ticks, np.int64)


def passes_rule(candidate: dict, reference: dict) -> bool:
    return (candidate["window"]["accuracy"] > reference["window"]["accuracy"]
            and candidate["steps"]["balanced_accuracy"] >= reference["steps"]["balanced_accuracy"])


# ---------- subcommands ----------

def official_segments(csv_path: Path) -> tuple[list[tuple[float, float, int]], list[dict]]:
    import train_universal_semantic_model as semantic
    from train_pendulum_action_model import LABELS, read_segments

    rows, mapped = [], []
    for s in read_segments(csv_path, label_mode="legacy"):
        action = semantic.PENDULUM_TO_ACTION[LABELS[s.label_index]]
        rows.append((s.start_s, s.end_s, semantic.ACTIONS.index(action)))
        mapped.append({"start_s": s.start_s, "end_s": s.end_s, "step_label": s.step_label,
                       "label6": LABELS[s.label_index], "action": action})
    return rows, mapped


def spec_for(name: str):
    from train_pendulum_action_model import DatasetSpec
    directory = DATA / name
    return DatasetSpec(dataset_id=name, dataset_dir=directory, media_dir=directory / "mediapipe_action_lite_hands",
                       frames_dir=directory / "frames_5fps", segments_csv=directory / "action_segments.csv")


def run_rgb() -> None:
    import torch
    from improve_pendulum_action_model import BACKBONE, rgb_features
    from lab_operation_image_probe import load_backbone

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    (FEATURES / "rgb").mkdir(parents=True, exist_ok=True)
    backbone = load_backbone(BACKBONE, device)
    for name in TIER1 + CONTROL:
        print(name, rgb_features(spec_for(name), FEATURES / "rgb", backbone, device).shape, flush=True)


def run_freeze() -> None:
    if CANDIDATES.exists():
        raise FileExistsError(f"{CANDIDATES} is write-once")
    payload = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Frozen before any Tier-1 prediction was computed. Tier-1 labels were only hashed (and their step_label "
                "column checked to be parseable by the official mapping); no candidate was run on Tier-1.",
        "tier1": TIER1, "strict_subset_excluding_flagged": STRICT, "flagged": FLAGGED, "control": CONTROL,
        "reference_heldout": REFERENCE, "candidates": CANDIDATE_SPECS,
        "postprocessing": {"steps": LEGACY, "window_metric": "raw probabilities, 6-action mask (audit_v3_dino_blend.bench_mask)"},
        "metrics": ["window accuracy on 6 pendulum actions (0.5 s served grid, unlabelled windows excluded)", "macro recall",
                    "per-class recall/precision (handle_equipment=静止/准备, release_timing=释放)",
                    "steps via evaluate_universal_steps.evaluate_video experiment=mechanics: agreement, hit, miss, false, "
                    "balanced accuracy=(hit/(hit+miss)+reject/(reject+false))/2", "auto score vs label score gap"],
        "decision_rule": "A candidate is a real improvement only if, pooled over the 3 Tier-1 videos, its window accuracy "
                         "> v3_reference AND its step balanced accuracy >= v3_reference. Per-video values reported; "
                         "strict 2-video subset and control reported separately and do not change the verdict. n=3 videos "
                         "cannot establish statistical significance.",
        "inputs_sha256": hash_inputs(input_files()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    CANDIDATES.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("frozen", len(payload["inputs_sha256"]), "inputs")


def run_evaluate() -> None:
    import torch

    report_path = OUT / "report.json"
    if report_path.exists():
        raise FileExistsError(f"{report_path} exists; Tier-1 is evaluated once")
    frozen = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    verify_hashes(frozen["inputs_sha256"])
    import audit_v3_dino_blend as audit
    import evaluate_universal_steps as steps
    import postprocess_defaults
    import predict_universal_video as served
    import train_universal_semantic_model as semantic
    import train_vjepa2_context_model as vjepa
    from calibrate_hand_context_model import load_arm, sharpen
    from train_hand_context_model import fit_arm, probabilities
    from train_temporal_segmentation import SEED, SUSPECT_SOURCES, window_head_probabilities

    active = postprocess_defaults.serve().as_dict()
    if any(active[k] != v for k, v in LEGACY.items()):
        raise RuntimeError(f"served post-processing is not legacy: {active}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25)
    torch.set_num_threads(4)
    actions = semantic.ACTIONS
    train_a, _ = semantic.annotated_videos(None, torch.device("cpu"))
    train_p, pendulum_tests = semantic.pendulum_videos(None, torch.device("cpu"))
    train = train_a + train_p
    inputs = vjepa.Inputs(ROOT / "output/dinov2-20261102/features", ROOT / "output/hand-crop-20261102/features",
                          train + pendulum_tests)
    videos = {}
    for name in TIER1 + CONTROL:
        rgb = np.load(FEATURES / "rgb" / f"{name}.npy")
        with np.load(FEATURES / "dino" / f"{name}.npz") as d, np.load(FEATURES / "vjepa" / f"{name}.npz") as v:
            if len(d["global"]) != len(rgb):
                raise ValueError(f"DINO features misaligned for {name}")
            inputs.stored[id(rgb)] = {"global": d["global"], "hand": d["hand"], "present": d["present"],
                                      "vjepa": vjepa.per_frame(v["ends"], v["features"], len(rgb))}
        videos[name] = {"id": name, "rgb": rgb, "csv": DATA / name / "action_segments.csv"}
    from action_benchmark_manifest import load_benchmark_manifest
    from improve_pendulum_action_model import BENCHMARK

    manifest = load_benchmark_manifest(Path(BENCHMARK), ROOT, allow_hash_mismatch=False)
    csv_by_id = {item.to_dataset_spec().dataset_id: item.to_dataset_spec().segments_csv
                 for item in manifest.datasets_for("model1", "independent-test")}
    official = {v["id"]: v for v in pendulum_tests}
    for name in REFERENCE:
        videos[name] = {"id": name, "rgb": official[name]["rgb"], "csv": Path(csv_by_id[name])}

    head, _ = served.load_members(served.MODEL_DIR, device)
    members = {arm: load_arm(ROOT / "output/dinov2-20261102/candidate", arm, device) for arm in ("dino", "dinohand")}
    members["vjepa"] = [fit_arm(train, inputs, "vjepa", device, SEED + seed) for seed in range(5)]
    cache: dict = {}

    def part(video: dict, arm: str) -> np.ndarray:
        key = (id(video["rgb"]), len(video["times"]), arm)
        if key not in cache:
            cache[key] = (window_head_probabilities(head, video, device) if arm == "v3"
                          else probabilities(members[arm], inputs(video, arm), device))
        return cache[key]

    def make(spec: dict):
        def fn(video: dict) -> np.ndarray:
            mixed = sum(w * part(video, arm) for arm, w in spec["weights"].items())
            return mixed if spec["sharpen"] is None else sharpen(mixed, spec["sharpen"])
        return fn

    six = [actions.index(a) for a in PENDULUM6]
    claims = json.loads(HELDOUT_CLAIMS.read_text(encoding="utf-8"))["tiers"]
    clean = [v for v in pendulum_tests if v["source"] not in SUSPECT_SOURCES]
    report = {"frozen_utc": frozen["frozen_utc"], "evaluated_utc": datetime.now(timezone.utc).isoformat(),
              "postprocessing": active, "segments": {}, "candidates": {}}
    for name, video in videos.items():
        segments, mapped = official_segments(video["csv"])
        video["times"] = served.window_times(len(video["rgb"]))
        video["grid_labels"] = truth_on_grid(video["times"], segments)
        video["labels"] = truth_ticks(segments)
        report["segments"][name] = {"mapped": mapped, "grid_windows": int(len(video["times"])),
                                    "unlabelled_grid_windows": int((video["grid_labels"] < 0).sum())}
    for cname, spec in CANDIDATE_SPECS.items():
        fn = make(spec)

        def classify(rgb: np.ndarray, _members, _device, fn=fn) -> tuple[np.ndarray, np.ndarray]:
            times = served.window_times(len(rgb))
            return fn({"rgb": rgb, "times": times}), times

        steps.classify = classify
        per_video = {}
        for name, video in videos.items():
            masked = audit.bench_mask(fn(video))
            row = steps.evaluate_video(video, "mechanics", [], torch.device("cpu"), actions)
            per_video[name] = {"window": window_metrics(video["grid_labels"], masked.argmax(1), six, PENDULUM6),
                               "steps": step_summary([row]), "step_rows": row,
                               "y": video["grid_labels"].tolist(), "pred": masked.argmax(1).tolist()}

        def pooled(names: list[str]) -> dict:
            y = np.concatenate([np.asarray(per_video[n]["y"]) for n in names])
            p = np.concatenate([np.asarray(per_video[n]["pred"]) for n in names])
            return {"window": window_metrics(y, p, six, PENDULUM6), "steps": step_summary([per_video[n]["step_rows"] for n in names])}

        # Reproduction check on the official held-out windows (already seen; only confirms the heads are the same).
        y4 = np.concatenate([v["labels"] for v in clean])
        p4 = np.concatenate([audit.bench_mask(fn(v)) for v in clean])
        claim = claims[TIER_KEYS[cname]]["pendulum_4"]["accuracy"]
        report["candidates"][cname] = {
            "spec": spec, "tier1": pooled(TIER1), "tier1_strict": pooled(STRICT), "control": pooled(CONTROL),
            "reference_heldout4": pooled(REFERENCE),
            "per_video": {n: {k: per_video[n][k] for k in ("window", "steps")} | {
                "auto_score": per_video[n]["step_rows"]["auto_score"], "label_score": per_video[n]["step_rows"]["label_score"],
                "step_rows": per_video[n]["step_rows"]["steps"]} for n in per_video},
            "reproduction_official_pendulum4": {"recomputed": float((p4.argmax(1) == y4).mean()), "claimed": claim}}
        print(cname, "tier1", report["candidates"][cname]["tier1"]["window"]["accuracy"],
              report["candidates"][cname]["tier1"]["steps"]["balanced_accuracy"], flush=True)
    reference = report["candidates"]["v3_reference"]["tier1"]
    report["decision"] = {c: passes_rule(r["tier1"], reference) for c, r in report["candidates"].items() if c != "v3_reference"}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "report.txt").write_text(render(report), encoding="utf-8")
    print(render(report))


def fmt(value, scale: float = 100.0) -> str:
    return "-" if value is None else f"{value * scale:.1f}"


def render(report: dict) -> str:
    lines = ["candidate | scope | win acc | macro rec | static R/P | release R | step agree | hit/miss/false | bal acc | score gap"]
    for cname, item in report["candidates"].items():
        scopes = [("tier1", item["tier1"]), ("tier1_strict", item["tier1_strict"]), ("control", item["control"]),
                  ("ref_heldout4", item["reference_heldout4"])] + [(n, item["per_video"][n]) for n in TIER1]
        for scope, s in scopes:
            w, st = s["window"], s["steps"]
            static, release = w["per_class"]["handle_equipment"], w["per_class"]["release_timing"]
            gap = st["mean_score_gap"]
            lines.append(f"{cname} | {scope} | {fmt(w['accuracy'])} | {fmt(w['macro_recall'])} | "
                         f"{fmt(static['recall'])}/{fmt(static['precision'])} | {fmt(release['recall'])} | "
                         f"{st['agree']}/{st['steps']} | {st['hit']}/{st['miss']}/{st['false']} | "
                         f"{fmt(st['balanced_accuracy'])} | {'-' if gap is None else f'{gap:.1f}'}")
        rep = item["reproduction_official_pendulum4"]
        lines.append(f"{cname} | reproduction official pendulum_4 | recomputed {fmt(rep['recomputed'])} vs claimed {fmt(rep['claimed'])}")
    lines.append("decision (beats v3 window acc AND step bal acc not lower, pooled Tier-1): " + json.dumps(report["decision"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("rgb", "freeze", "evaluate"))
    command = parser.parse_args().command
    {"rgb": run_rgb, "freeze": run_freeze, "evaluate": run_evaluate}[command]()


if __name__ == "__main__":
    main()
