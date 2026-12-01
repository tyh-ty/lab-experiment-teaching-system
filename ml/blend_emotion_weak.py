"""Predeclared validation-only interpolation; never consumes main test results."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import train_emotion_weak as weak


def merge(first, second, alpha):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Blend alpha must be between zero and one")
    if any(not np.array_equal(first[key], second[key]) for key in ("mean", "scale")):
        raise ValueError("Only heads sharing the exact training-only scaler can merge")
    return {"w1": np.concatenate([first["w1"], second["w1"]]), "b1": np.concatenate([first["b1"], second["b1"]]),
            "w2": np.concatenate([(1 - alpha) * first["w2"], alpha * second["w2"]], axis=1),
            "b2": (1 - alpha) * first["b2"] + alpha * second["b2"], "mean": first["mean"].copy(), "scale": first["scale"].copy()}


def read_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def run():
    directory = weak.DEST / "blend"
    directory.mkdir(exist_ok=False)
    protocol = weak.read_json(weak.DEST / "protocol.json")
    weak.verify_frozen_inputs(protocol)
    plan_path = weak.DEST / "blend-plan.json"
    plan = weak.read_json(plan_path)
    lock = weak.read_json(weak.DEST / "all-selections-frozen.json")
    if not lock["all_planned_arms_complete"] or weak.sha256(weak.DEST / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError("All original selections must freeze first")
    script_sha = weak.sha256(__file__)
    test_sha = weak.sha256(Path(__file__).with_name("test_blend_emotion_weak.py"))
    weak.save_once(directory / "protocol.json", {"plan": plan, "plan_sha256": weak.sha256(plan_path), "script_sha256": script_sha, "tests_sha256": test_sha,
                    "main_lock_sha256": weak.sha256(weak.DEST / "all-selections-frozen.json"), "main_test_results_read": False,
                    "candidate_selection_source": "all five weak_priority heads locked by historical validation; original test results/predictions never loaded"})
    manifest = weak.read_json(weak.ROOT / "output/emotion-expw-full-20261026/work/data-manifest.json")
    original = read_state(weak.OLD / "runs/100000/selected-head.npz")
    validation = {r: weak.load_cache(weak.OLD / "features" / (r + ".npz"), weak.row_digest(manifest["roles"][r])) for r in weak.VAL}
    baseline_logits = {r: weak.predict(a, original) for r, a in validation.items()}
    baseline = {r: weak.metrics(validation[r]["truth"], z) for r, z in baseline_logits.items()}
    best = {"arm": "previous_100k", "alpha": 0., "epoch": 42, "score": weak.selection_score(baseline), "validation": baseline}
    state_best = original
    grid = []
    for arm in weak.ARMS:
        name = arm["name"]
        selected_path = weak.DEST / "runs" / name / "selection.json"
        if weak.sha256(selected_path) != lock["selection_sha256"][name]:
            raise ValueError("Main selection changed")
        item = weak.read_json(selected_path)["choices"]["weak_priority"]
        if weak.sha256(item["path"]) != item["sha256"]:
            raise ValueError("Main head changed")
        state = read_state(item["path"])
        logits = {r: weak.predict(a, state) for r, a in validation.items()}
        for alpha in plan["alpha_grid"]:
            values = {r: weak.metrics(validation[r]["truth"], (1 - alpha) * baseline_logits[r] + alpha * logits[r]) for r in weak.VAL}
            candidate = {"arm": name, "alpha": alpha, "epoch": item["epoch"], "score": weak.selection_score(values), "validation": values, "protected": weak.protected(values, baseline)}
            grid.append(candidate)
            if candidate["protected"] and candidate["score"] > best["score"] + 1e-12:
                best = candidate
                state_best = merge(original, state, alpha)
    head_path = directory / "selected-head.npz"
    np.savez_compressed(head_path, **state_best)
    weak.save_once(directory / "validation-grid.json", grid)
    selection = {**best, "path": str(head_path), "sha256": weak.sha256(head_path), "test_arrays_read": False,
                 "script_sha256": script_sha, "tests_sha256": test_sha, "main_test_results_read": False,
                 "hidden_units": int(state_best["w1"].shape[0]), "plan_sha256": weak.sha256(plan_path)}
    weak.save_once(directory / "selection.json", selection)
    selection_sha = weak.sha256(directory / "selection.json")
    # First test-array access for this stage, after alpha/model is frozen.
    evaluation = {}
    for role in weak.TEST:
        cache = weak.load_cache(weak.OLD / "features" / (role + ".npz"), weak.row_digest(manifest["roles"][role]))
        weak.validate_rows(cache, manifest["roles"][role])
        outputs = {"previous_100k": weak.predict(cache, original), "protected_blend": weak.predict(cache, state_best)}
        evaluation[role] = {name: weak.metrics(cache["truth"], z) for name, z in outputs.items()}
        np.savez_compressed(directory / (role + "-predictions.npz"), truth=cache["truth"], **outputs)
    if weak.sha256(__file__) != script_sha or weak.sha256(Path(__file__).with_name("test_blend_emotion_weak.py")) != test_sha or weak.sha256(directory / "selection.json") != selection_sha:
        raise ValueError("Blend stage frozen code/selection changed")
    weak.save_once(directory / "results.json", {"selection": selection, "selection_sha256": selection_sha, "test": evaluation,
                   "main_test_results_read": False, "test_passes": 1, "scope": "validation-only blend, historical fixed tests not blind, not camera acceptance"})
    print({k: best[k] for k in ("arm", "alpha", "epoch", "score")}, flush=True)


if __name__ == "__main__":
    run()
