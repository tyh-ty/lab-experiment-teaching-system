"""Compare frozen postprocess settings on content-cluster-isolated training OOF only."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv_postprocess as cv
import cv_postprocess_run as post
import numpy as np
import postprocess_defaults as defaults

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/codex_accuracy_prior_20261102/default_postprocess"
DATA = ROOT / "output/codex_accuracy_prior_20261102/clean_oof/oof.npz"


def summarize(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(t and p for t, p in pairs)
    fn = sum(t and not p for t, p in pairs)
    fp = sum(not t and p for t, p in pairs)
    tn = sum(not t and not p for t, p in pairs)
    return {"steps": len(pairs), "hit": tp, "miss": fn, "false": fp, "reject": tn,
            "agreement": (tp + tn) / len(pairs),
            "balanced_accuracy": ((tp / (tp + fn)) + (tn / (tn + fp))) / 2,
            "f1": 2 * tp / (2 * tp + fp + fn)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "report.json").exists():
        raise FileExistsError("Report already exists")
    loaded = defaults.load()
    with np.load(DATA, allow_pickle=False) as stored:
        ids, times, y, p, folds = (stored[k] for k in ("video", "time", "truth", "rgb", "fold"))
        actions = stored["actions"].tolist()
    with post.SPLIT.open(encoding="utf-8-sig") as stream:
        rows = {r["video_id"]: r for r in csv.DictReader(stream) if r["split"] == "train"}
    if set(ids.tolist()) != set(rows):
        raise ValueError("OOF video set differs from training-only manifest")
    videos = []
    for key in dict.fromkeys(ids.tolist()):
        mask = ids == key
        experiment = cv.experiment_for(key, rows[key]["frames_dir"], set(post._PROTOCOLS))
        videos.append({"id": key, "times": times[mask], "labels": y[mask], "p": p[mask],
                       "fold": int(folds[mask][0]), "experiment": experiment,
                       "allowed": post.allowed_actions(experiment) if experiment else None})
    report = {"source_sha256": loaded["source_sha256"], "contract_sha256": loaded["contract_sha256"],
              "served": loaded["served_name"], "oof_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
              "videos": len(videos), "windows": len(y), "arms": {}}
    for name, settings in (("legacy", defaults.legacy_params()), ("selected", defaults.default_params())):
        params = cv.PostParams(**asdict(settings))
        pairs = [pair for v in videos if v["experiment"] for pair in post.oof_steps(v, params, actions)]
        folds_result = {str(f): summarize([pair for v in videos if v["experiment"] and v["fold"] == f
                                          for pair in post.oof_steps(v, params, actions)]) for f in range(3)}
        report["arms"][name] = {"params": asdict(settings),
                                "windows": post.window_metrics(videos, params.smoothing_windows,
                                                               params.background_bias, actions),
                                "steps": summarize(pairs), "step_folds": folds_result}
    with (OUT / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
