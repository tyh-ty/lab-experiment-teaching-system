"""Select v3 post-processing on training-source OOF probabilities, then score held-out once.

Stage ``select`` reads only output/dinov2-20261102/model/oof.npz (the leave-source-out RGB head,
same ViT-S features and window layout as v3, one member per fold) and the training split; it
writes selection.json with a hash and refuses to overwrite it. Stage ``heldout`` loads that
file, checks the hash, and scores current constants vs the selection on the same scopes as
evaluate_vjepa2_tiers.tier_report, with original and corrected labels (corrections in memory).
Nothing in the served script, the model directory or the annotation files is modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))
import cv_postprocess as cv
import predict_universal_video as served
from experiment_evaluation import _PROTOCOLS, MIN_EVIDENCE_SECONDS, build_protocol, evaluate_experiment

OUT = ROOT / "output/accuracy-bottleneck-20261102-claude"
OOF = ROOT / "output/dinov2-20261102/model/oof.npz"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
CORRECTIONS = ROOT / "output/label-review-20261102-claude/corrections.json"


def allowed_actions(experiment: str) -> list[str]:
    protocol = build_protocol(experiment)
    return sorted({label for step in protocol["steps"] for label in step["acceptedLabels"]})


def oof_videos(corrected: bool) -> tuple[list[dict], list[str]]:
    with np.load(OOF, allow_pickle=False) as stored:
        ids, times, truth, fold, rgb = stored["video"], stored["time"], stored["truth"], stored["fold"], stored["rgb"]
        actions = stored["actions"].tolist()
    if corrected:
        fixes = [c for c in json.loads(CORRECTIONS.read_text(encoding="utf-8"))["corrections"] if c["split"] == "train"]
        truth = cv.apply_corrections(ids, times, truth, fixes, actions)
    with SPLIT.open(encoding="utf-8-sig") as stream:
        frames = {row["video_id"]: row["frames_dir"] for row in csv.DictReader(stream) if row["split"] == "train"}
    videos = []
    for video_id in dict.fromkeys(ids.tolist()):
        picked = ids == video_id
        experiment = cv.experiment_for(video_id, frames.get(video_id, ""), set(_PROTOCOLS))
        videos.append({"id": video_id, "times": times[picked], "labels": truth[picked], "p": rgb[picked],
                       "fold": int(fold[picked][0]), "experiment": experiment,
                       "allowed": allowed_actions(experiment) if experiment else None})
    return videos, actions


def oof_steps(video: dict, params: cv.PostParams, actions: list[str]) -> list[tuple[bool, bool]]:
    """(truth, detected) per scored step; truth seconds use this video's own window stride."""
    protocol = build_protocol(video["experiment"])
    p = cv.apply_background_bias(video["p"], params.background_bias)
    with cv.served_constants(params):
        observations = served.recognize(p, video["times"], actions, video["allowed"])
    evaluation = evaluate_experiment(protocol, observations, {"name": "universal"})
    stride = cv.stride_of(video["times"])
    rows = []
    for step in evaluation["steps"]:
        if not step["acceptedLabels"]:
            continue
        seconds = float(np.isin(video["labels"], [actions.index(a) for a in step["acceptedLabels"]]).sum()) * stride
        rows.append((seconds >= MIN_EVIDENCE_SECONDS, bool(step["score"])))
    return rows


def window_metrics(videos: list[dict], windows: int, bias: float, actions: list[str]) -> dict:
    y, served_pred, raw_pred = [], [], []
    for v in videos:
        p = cv.apply_background_bias(v["p"], bias)
        raw_pred.append(cv.smooth_windows(p, windows).argmax(1))
        masked = served.restrict(p, actions, v["allowed"]) if v["allowed"] else p
        served_pred.append(cv.smooth_windows(masked, windows).argmax(1))
        y.append(v["labels"])
    y, sp, rp = np.concatenate(y), np.concatenate(served_pred), np.concatenate(raw_pred)
    return {"window_accuracy": float((sp == y).mean()), "window_macro": cv.macro_recall(y, sp),
            "raw_accuracy": float((rp == y).mean()), "raw_macro": cv.macro_recall(y, rp)}


def run_trials(videos: list[dict], actions: list[str]) -> list[dict]:
    mapped = [v for v in videos if v["experiment"]]
    cache = {}
    trials = []
    for params in cv.grid():
        key = (params.smoothing_windows, params.background_bias)
        if key not in cache:
            cache[key] = window_metrics(videos, *key, actions)
        per_fold = {}
        for v in mapped:
            for truth, detected in oof_steps(v, params, actions):
                row = per_fold.setdefault(v["fold"], [0, 0, 0, 0])
                row[0] += truth == detected
                row[1] += 1
                row[2] += truth and not detected
                row[3] += detected and not truth
        trials.append({"params": params, **cache[key], "step_agree": sum(r[0] for r in per_fold.values()),
                       "step_total": sum(r[1] for r in per_fold.values()), "miss": sum(r[2] for r in per_fold.values()),
                       "false": sum(r[3] for r in per_fold.values()),
                       "per_fold_agree": {str(k): f"{r[0]}/{r[1]}" for k, r in sorted(per_fold.items())}})
    return trials


def diagnostics(videos: list[dict], actions: list[str]) -> dict:
    """Bottleneck evidence on OOF only: per-class recall vs training windows, background sink."""
    y = np.concatenate([v["labels"] for v in videos])
    pred = np.concatenate([v["p"] for v in videos]).argmax(1)
    sources = {}
    for v in videos:
        for c in np.unique(v["labels"]):
            sources.setdefault(int(c), set()).add(v["id"])
    per_class = [{"action": actions[c], "train_windows": int((y == c).sum()), "videos": len(sources.get(c, ())),
                  "oof_recall": round(float((pred[y == c] == c).mean()), 3),
                  "top_confusion": actions[int(np.bincount(pred[(y == c) & (pred != c)], minlength=len(actions)).argmax())]
                  if ((y == c) & (pred != c)).any() else None} for c in np.unique(y)]
    wrong = pred != y
    counts = np.array([r["train_windows"] for r in per_class])
    recalls = np.array([r["oof_recall"] for r in per_class])
    order = np.argsort(np.argsort(counts)), np.argsort(np.argsort(recalls))
    return {"windows": int(len(y)), "accuracy": float((~wrong).mean()), "macro_recall": cv.macro_recall(y, pred),
            "errors": int(wrong.sum()),
            "errors_predicted_background": int((wrong & (pred == 0)).sum()),
            "errors_truth_background": int((wrong & (y == 0)).sum()),
            "spearman_windows_vs_recall": float(np.corrcoef(*order)[0, 1]),
            "per_class": sorted(per_class, key=lambda r: r["oof_recall"])}


def stage_select() -> None:
    target = OUT / "selection.json"
    if target.exists():
        raise FileExistsError(f"{target} exists; selection is written once before held-out scoring")
    started = time.monotonic()
    result = {}
    for name, corrected in (("original", False), ("corrected_train_labels", True)):
        videos, actions = oof_videos(corrected)
        trials = run_trials(videos, actions)
        chosen, reason = cv.select(trials, cv.CURRENT)
        base = next(t for t in trials if t["params"] == cv.CURRENT)
        top = sorted(trials, key=lambda t: (t["step_agree"], t["window_macro"]), reverse=True)[:10]
        dump = lambda t: {**{k: v for k, v in t.items() if k != "params"}, "params": t["params"].as_dict()}
        result[name] = {"reason": reason, "chosen": dump(chosen), "current": dump(base), "top10_by_steps": [dump(t) for t in top],
                        "mapped_videos": sum(bool(v["experiment"]) for v in videos), "videos": len(videos),
                        "unmapped": [v["id"] for v in videos if not v["experiment"]]}
        if name == "original":
            result["diagnostics_oof_rgb"] = diagnostics(videos, actions)
            (OUT / "oof-trials.json").write_text(json.dumps([dump(t) for t in trials], ensure_ascii=False, indent=0), encoding="utf-8")
        print(name, reason, "chosen", chosen["params"], chosen["step_agree"], "/", chosen["step_total"],
              "current", base["step_agree"], round(base["window_accuracy"], 4), round(chosen["window_accuracy"], 4), flush=True)
    selection = {"rule": cv.__doc__.split("Selection rule")[1].strip(), "grid": cv.GRID, "max_window_drop": cv.MAX_WINDOW_DROP,
                 "min_step_gain": cv.MIN_STEP_GAIN, "current": cv.CURRENT.as_dict(), "oof_source": str(OOF.relative_to(ROOT)),
                 "selected_on": "original", "selected": result["original"]["chosen"]["params"],
                 "selected_reason": result["original"]["reason"], "evidence": result,
                 "seconds": round(time.monotonic() - started, 1)}
    selection["sha256"] = cv.selection_hash({k: v for k, v in selection.items() if k not in ("evidence", "seconds")})
    target.write_text(json.dumps(selection, ensure_ascii=False, indent=1), encoding="utf-8")
    print("selection written", selection["selected"], selection["sha256"], flush=True)


def load_selection() -> cv.PostParams:
    selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    digest = cv.selection_hash({k: v for k, v in selection.items() if k not in ("evidence", "seconds", "sha256")})
    if digest != selection["sha256"]:
        raise ValueError("selection.json hash mismatch")
    return cv.PostParams(**selection["selected"])


def served_window_scopes(fn, annotated: list[dict], pendulum: list[dict], params: cv.PostParams, tiers) -> dict:
    """Window accuracy after the served smoothing span (tier_report scores unsmoothed windows)."""
    audit, semantic = tiers.audit, tiers.semantic
    actions = semantic.ACTIONS
    independent = [v for v in annotated if v["id"] != semantic.SAME_SESSION]
    mapped = [v for v in independent if v["id"] in audit.steps.EXPERIMENT_BY_VIDEO]
    clean = [v for v in pendulum if v["source"] not in tiers.SUSPECT_SOURCES]

    def post(v: dict, kind: str) -> np.ndarray:
        p = fn(v)
        if kind == "bench":
            p = audit.bench_mask(p)
            p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
        elif kind == "page":
            p = served.restrict(p, actions, tiers.allowed_for(audit.steps.EXPERIMENT_BY_VIDEO[v["id"]]))
        return cv.smooth_windows(p, cv.windows_for_stride(params.smoothing_windows, cv.stride_of(v["times"])))

    def row(videos: list[dict], kind: str) -> dict:
        y = np.concatenate([v["labels"] for v in videos])
        pred = np.concatenate([post(v, kind).argmax(1) for v in videos])
        return {"windows": int(len(y)), "accuracy": float((pred == y).mean()), "macro_recall": cv.macro_recall(y, pred)}

    return {"pendulum_6": row(pendulum, "bench"), "pendulum_4": row(clean, "bench"),
            "other_15": row(independent, "raw"), "page_13": row(mapped, "page")}


def stage_heldout() -> None:
    import torch

    import evaluate_vjepa2_tiers as tiers
    import train_dinov2_context_model as dino
    target = OUT / "report.json"
    if target.exists():
        raise FileExistsError(f"{target} exists; held-out is scored once")
    selected = load_selection()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    semantic = tiers.semantic
    _, annotated = semantic.annotated_videos(None, device)
    _, pendulum = semantic.pendulum_videos(None, device)
    upload = dino.real_video(ROOT / "output/user-pendulum-review-20261031/ai-confirmed-segments.json", device)
    head, _ = served.load_members(served.MODEL_DIR, device)
    cache: dict = {}

    def v3(video: dict) -> np.ndarray:
        key = (id(video["rgb"]), len(video["times"]))
        if key not in cache:
            cache[key] = tiers.window_head_probabilities(head, video, device)
        return cache[key]

    corrections = json.loads(CORRECTIONS.read_text(encoding="utf-8"))["corrections"]
    original_labels = {v["id"]: v["labels"] for v in annotated}
    report = {"selected": selected.as_dict(), "current": cv.CURRENT.as_dict(), "labels": {}}
    for label_set in ("original", "corrected"):
        for v in annotated:
            labels = original_labels[v["id"]].copy()
            if label_set == "corrected":
                for fix in (c for c in corrections if c["video"] == v["id"]):
                    labels[(v["times"] >= fix["start"]) & (v["times"] < fix["end"])] = semantic.ACTIONS.index(fix["to"])
            v["labels"] = labels
        report["labels"][label_set] = {}
        for name, params in (("v3_current", cv.CURRENT), ("v3_cv_post", selected)):
            fn = lambda v, b=params.background_bias: cv.apply_background_bias(v3(v), b)
            with cv.served_constants(params):
                item = tiers.tier_report(fn, annotated, pendulum, upload)
            item["served_window"] = served_window_scopes(fn, annotated, pendulum, params, tiers)
            report["labels"][label_set][name] = item
            print(label_set, name, {k: round(item[k]["accuracy"] * 100, 2) for k in ("pendulum_6", "pendulum_4", "other_15", "page_13")},
                  {k: round(r["accuracy"] * 100, 2) for k, r in item["served_window"].items()},
                  "steps", item["steps_19_videos"]["agree"], item["steps_17_videos"]["agree"],
                  "upload", item["upload"]["score"], flush=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def stage_breakdown() -> None:
    """Per-video step differences for the two already-scored settings (no new parameters)."""
    import torch

    import evaluate_vjepa2_tiers as tiers
    selected = load_selection()
    device = torch.device("cpu")
    semantic = tiers.semantic
    _, annotated = semantic.annotated_videos(None, device)
    _, pendulum = semantic.pendulum_videos(None, device)
    head, _ = served.load_members(served.MODEL_DIR, device)
    rows = {}
    for name, params in (("v3_current", cv.CURRENT), ("v3_cv_post", selected)):
        fn = lambda v, b=params.background_bias: cv.apply_background_bias(tiers.window_head_probabilities(head, v, device), b)
        with cv.served_constants(params):
            rows[name] = tiers.audit.step_results(fn, annotated, pendulum)
    changed = []
    for video, row in rows["v3_current"].items():
        new = rows["v3_cv_post"][video]
        for before, after in zip(row["steps"], new["steps"], strict=True):
            if before["detected"] != after["detected"]:
                changed.append({"video": video, "experiment": row["experiment"], "step": before["step"], "truth": before["truth"],
                                "current": before["detected"], "cv_post": after["detected"]})
    scores = {v: {"label": r["label_score"], "current": r["auto_score"], "cv_post": rows["v3_cv_post"][v]["auto_score"]}
              for v, r in rows["v3_current"].items()}
    (OUT / "step-breakdown.json").write_text(json.dumps({"changed_steps": changed, "scores": scores}, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    for item in changed:
        print(item, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "heldout", "breakdown"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"select": stage_select, "heldout": stage_heldout, "breakdown": stage_breakdown}[args.stage]()


if __name__ == "__main__":
    main()
