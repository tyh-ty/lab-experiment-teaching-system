"""Neutral/sadness boundary continuation of the weak_focal protected emotion head.

Stage 1 (``--declare``): write the write-once protocol (selection rule, hyperparameters,
script/test/input hashes) before any training.
Stage 2 (``--run``): train the fixed arms on training caches, select on validation only,
freeze every selection, then open the three historical test caches exactly once.

Reuses loading, provenance verification and metrics from ``train_emotion_weak``.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_emotion_weak as weak  # noqa: E402

ROOT = weak.ROOT
OLD = weak.OLD
CLASSES = weak.CLASSES
VAL = weak.VAL
TEST = weak.TEST
DEST = ROOT / "output/emotion-boundary-20261102-claude"
WEAK_DIR = ROOT / "output/emotion-weak-20261102"
WARM_HEAD = WEAK_DIR / "blend/selected-head.npz"
WARM_HEAD_SHA = "5643064e57184df31015738090c274c02e7b14d8a7b8f49ca3bd9a284590c3ba"
OLD_HEAD = OLD / "runs/100000/selected-head.npz"
DATA_MANIFEST = ROOT / "output/emotion-expw-full-20261026/work/data-manifest.json"
NEUTRAL, SADNESS = CLASSES.index("neutral"), CLASSES.index("sadness")
FEAR, DISGUST = CLASSES.index("fear"), CLASSES.index("disgust")
WEAK_CLASSES = (FEAR, DISGUST)
SCORE_WEIGHTS = {"macro_f1": .6, "pooled_weak_recall": .2, "pooled_ns_f1": .2}
K_CONSECUTIVE = 3
EPS = 1e-12
CAL_GRID = tuple(round(float(b), 2) for b in np.arange(-1.0, 1.0001, .05))
CAL_MIN_GAIN = .002

BASE_ARM = {"power": .5, "weak_boost": 1.5, "gamma": 1., "hard": 1.25, "hard_exclude": ["expw"],
            "anchor": .3, "ns_margin": 0., "ns_mine": 1., "ns_hinge": 0., "train": True}
ARMS = [
    {**BASE_ARM, "name": "cap_control"},
    {**BASE_ARM, "name": "ns_margin", "ns_margin": .5},
    {**BASE_ARM, "name": "ns_margin_mine", "ns_margin": .5, "ns_mine": 1.25},
    {**BASE_ARM, "name": "ns_pair_hinge", "ns_mine": 1.25, "ns_hinge": .5},
    {**BASE_ARM, "name": "calibration_only", "train": False},
]
CONFIG = {
    "seed": 20261102, "epochs": 30, "batch_size": 1024, "lr": 1e-4, "weight_decay": .01, "dropout": .1,
    "arms": ARMS, "hinge_margin": 1.0, "ns_boundary_gap": 1.0, "ns_mass_cap": .15,
    "score_weights": SCORE_WEIGHTS, "k_consecutive": K_CONSECUTIVE,
    "calibration": {"grid": [CAL_GRID[0], CAL_GRID[-1], .05], "min_gain": CAL_MIN_GAIN,
                    "form": "sadness logit += b, fitted on the three validation roles, frozen before test"},
    "warm_start": "weak_focal protected blend head (128 hidden) " + WARM_HEAD_SHA,
    "protection": "against both weak_focal protected head and 100k head: FER acc>=base-.005, others acc>=base-.01, "
                  "macroF1>=base-.01, neutral recall>=base-.03",
    "precision": "FP32", "deployment": "research only; no production files changed",
}


# ---------------------------------------------------------------- selection math
def pooled_confusion(values):
    return np.sum([np.asarray(values[r]["confusion"]) for r in VAL], axis=0)


def pooled_weak_recall(values):
    cm = pooled_confusion(values)
    correct = sum(cm[c, c] for c in WEAK_CLASSES)
    support = sum(cm[c].sum() for c in WEAK_CLASSES)
    return float(correct / support)


def pooled_ns_f1(values):
    cm = pooled_confusion(values)
    scores = []
    for c in (NEUTRAL, SADNESS):
        tp, predicted, support = cm[c, c], cm[:, c].sum(), cm[c].sum()
        precision = tp / predicted if predicted else 0.
        recall = tp / support if support else 0.
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.)
    return float(np.mean(scores))


def ns_confusions(confusion):
    cm = np.asarray(confusion)
    return {"neutral_to_sadness": int(cm[NEUTRAL, SADNESS]), "sadness_to_neutral": int(cm[SADNESS, NEUTRAL])}


def selection_score(values):
    if set(values) != set(VAL):
        raise ValueError("Only the three validation roles may select a model")
    mf1 = float(np.mean([values[r]["macro_f1"] for r in VAL]))
    return float(SCORE_WEIGHTS["macro_f1"] * mf1 + SCORE_WEIGHTS["pooled_weak_recall"] * pooled_weak_recall(values)
                 + SCORE_WEIGHTS["pooled_ns_f1"] * pooled_ns_f1(values))


def protected_against(values, baselines):
    """True only if values satisfy every guard relative to every baseline."""
    selection_score(values)
    return all(weak.protected(values, baseline) for baseline in baselines)


class ConsecutiveSelector:
    """Replace the best only after K consecutive eligible epochs that each beat it."""

    def __init__(self, epoch, score, payload, k=K_CONSECUTIVE):
        if k < 1:
            raise ValueError("K must be positive")
        self.k, self.streak = k, 0
        self.best = {"epoch": epoch, "score": score, "payload": payload}

    def update(self, epoch, score, eligible, payload):
        if eligible and score > self.best["score"] + EPS:
            self.streak += 1
        else:
            self.streak = 0
        if self.streak >= self.k:
            self.best = {"epoch": epoch, "score": score, "payload": payload}
            self.streak = 0
            return True
        return False


# ---------------------------------------------------------------- weighting
def hard_factors(truth, sources, teacher_logits, boost, exclude):
    if not np.isfinite(boost) or boost < 1 or boost > 1.25 + EPS:
        raise ValueError("Hard boost must lie in [1, 1.25]")
    truth, sources = np.asarray(truth), np.asarray(sources)
    wrong = np.isin(truth, WEAK_CLASSES) & (np.asarray(teacher_logits).argmax(1) != truth)
    allowed = ~np.isin(sources, list(exclude))
    return np.where(wrong & allowed, boost, 1.)


def ns_boundary_mask(truth, logits, gap):
    truth, logits = np.asarray(truth), np.asarray(logits)
    in_pair = np.isin(truth, (NEUTRAL, SADNESS))
    top2 = np.argsort(-logits, axis=1)[:, :2]
    top_pair = np.sort(top2, axis=1).tolist()
    pair_top2 = np.array([t == sorted((NEUTRAL, SADNESS)) for t in top_pair], dtype=bool)
    close = np.abs(logits[:, NEUTRAL] - logits[:, SADNESS]) < gap
    other = np.where(truth == NEUTRAL, SADNESS, NEUTRAL)
    swapped = logits.argmax(1) == other
    return in_pair & ((pair_top2 & close) | swapped)


def capped_factors(weights, mask, sources, boost, max_fraction):
    """Boost masked rows by at most `boost`, keeping each domain's boosted mass <= max_fraction."""
    if boost < 1 or not 0 < max_fraction < 1:
        raise ValueError("Invalid boost cap")
    weights, mask, sources = np.asarray(weights, float), np.asarray(mask, bool), np.asarray(sources)
    factors = np.ones(len(weights))
    applied = {}
    for source in np.unique(sources):
        domain = sources == source
        boosted = weights[domain & mask].sum()
        rest = weights[domain & ~mask].sum()
        limit = max_fraction * rest / ((1 - max_fraction) * boosted) if boosted > 0 else 1.
        factor = float(max(1., min(boost, limit)))
        factors[domain & mask] = factor
        applied[str(source)] = factor
    return factors, applied


def normalize_domains(weights, sources):
    weights = np.asarray(weights, float).copy()
    domains = np.unique(sources)
    for source in domains:
        mask = sources == source
        weights[mask] /= weights[mask].sum() * len(domains)
    return weights


def boost_counts(mask, truth, sources):
    return {str(s): {CLASSES[c]: int((mask & (sources == s) & (truth == c)).sum()) for c in range(7)
                     if (mask & (sources == s) & (truth == c)).any()} for s in np.unique(sources)}


# ---------------------------------------------------------------- losses
def margin_matrix(margin):
    cost = torch.zeros(7, 7)
    cost[NEUTRAL, SADNESS] = margin
    cost[SADNESS, NEUTRAL] = margin
    return cost


def cost_adjusted_logits(logits, truth, cost):
    """Cost-sensitive margin: add cost[y, j] to competitor logits before the loss."""
    return logits + cost.to(logits.device)[truth]


def pair_hinge(logits, truth, margin):
    in_pair = (truth == NEUTRAL) | (truth == SADNESS)
    other = torch.where(truth == NEUTRAL, torch.full_like(truth, SADNESS), torch.full_like(truth, NEUTRAL))
    gap = logits.gather(1, truth[:, None]).squeeze(1) - logits.gather(1, other[:, None]).squeeze(1)
    return torch.relu(margin - gap) * in_pair.float()


def apply_bias(logits, bias):
    out = np.array(logits, dtype=np.float64, copy=True)
    out[:, SADNESS] += bias
    return out


def fit_calibration(val_logits, truths, baselines):
    """Choose sadness-vs-neutral bias on validation only; returns (bias, score, values)."""
    if set(val_logits) != set(VAL):
        raise ValueError("Calibration may only use the three validation roles")
    def evaluate(b):
        values = {r: weak.metrics(truths[r], apply_bias(val_logits[r], b)) for r in VAL}
        return selection_score(values), protected_against(values, baselines), values
    zero_score, _, zero_values = evaluate(0.)
    best = (0., zero_score, zero_values)
    for b in sorted(CAL_GRID, key=lambda v: (abs(v), v)):
        score, safe, values = evaluate(b)
        if safe and score > best[1] + EPS:
            best = (b, score, values)
    if best[1] < zero_score + CAL_MIN_GAIN:
        return 0., zero_score, zero_values
    return best


# ---------------------------------------------------------------- model
class Head(nn.Module):
    def __init__(self, state, dropout):
        super().__init__()
        hidden = state["w1"].shape[0]
        self.first, self.last, self.drop = nn.Linear(384, hidden), nn.Linear(hidden, 7), nn.Dropout(dropout)
        with torch.no_grad():
            for p, key in ((self.first.weight, "w1"), (self.first.bias, "b1"), (self.last.weight, "w2"), (self.last.bias, "b2")):
                p.copy_(torch.from_numpy(np.asarray(state[key], np.float32)))

    def forward(self, features):
        return self.last(self.drop(torch.relu(self.first(features))))


def head_state(head, original):
    return {"w1": head.first.weight.detach().cpu().numpy().copy(), "b1": head.first.bias.detach().cpu().numpy().copy(),
            "w2": head.last.weight.detach().cpu().numpy().copy(), "b2": head.last.bias.detach().cpu().numpy().copy(),
            "mean": original["mean"].copy(), "scale": original["scale"].copy()}


def read_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def evaluate_val(validation, state, bias=0.):
    return {r: weak.metrics(a["truth"], apply_bias(weak.predict(a, state), bias)) for r, a in validation.items()}


# ---------------------------------------------------------------- training
def build_weights(arm, arrays, sources, teacher):
    truth = arrays["truth"]
    base = weak.sample_weights(truth, sources, arm["power"], arm["weak_boost"])
    hard = hard_factors(truth, sources, teacher, arm["hard"], arm["hard_exclude"])
    weights = normalize_domains(base * hard, sources)
    ns_mask = ns_boundary_mask(truth, teacher, CONFIG["ns_boundary_gap"]) if arm["ns_mine"] > 1 else np.zeros(len(truth), bool)
    applied = {}
    if ns_mask.any():
        factors, applied = capped_factors(weights, ns_mask, sources, arm["ns_mine"], CONFIG["ns_mass_cap"])
        weights = normalize_domains(weights * factors, sources)
    report = {"hard_boosted": boost_counts(hard > 1, truth, sources), "hard_total": int((hard > 1).sum()),
              "ns_boundary_boosted": boost_counts(ns_mask, truth, sources), "ns_total": int(ns_mask.sum()),
              "ns_factor_applied": applied,
              "ns_boosted_mass": {str(s): float(weights[ns_mask & (sources == s)].sum() * 3) for s in np.unique(sources)},
              "domain_mass": {str(s): float(weights[sources == s].sum()) for s in np.unique(sources)},
              "class_mass": {c: float(weights[truth == i].sum()) for i, c in enumerate(CLASSES)}}
    return weights, report


def train_arm(arm, arrays, sources, validation, warm, baselines):
    directory = DEST / "runs" / arm["name"]
    directory.mkdir(parents=True, exist_ok=False)
    seed = CONFIG["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    teacher = weak.predict(arrays, warm)
    weights, report = build_weights(arm, arrays, sources, teacher)
    warm_values = evaluate_val(validation, warm)
    warm_score = selection_score(warm_values)
    selectors = {"protected": ConsecutiveSelector(0, warm_score, (warm_values, warm)),
                 "unconstrained": ConsecutiveSelector(0, warm_score, (warm_values, warm))}
    history = []
    if arm["train"]:
        x = ((arrays["features"] - warm["mean"]) / warm["scale"]).astype(np.float32)
        tx, tz, ty, tw, tres = [torch.as_tensor(a, device="cuda") for a in (
            x, arrays["logits"].astype(np.float32), arrays["truth"].astype(np.int64), weights.astype(np.float32),
            (teacher - arrays["logits"]).astype(np.float32))]
        head = Head(warm, CONFIG["dropout"]).cuda()
        optimizer = torch.optim.AdamW(head.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
        cost = margin_matrix(arm["ns_margin"])
        n, start = len(sources), time.perf_counter()
        for epoch in range(1, CONFIG["epochs"] + 1):
            head.train()
            order = torch.as_tensor(np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(n), device="cuda")
            total = torch.zeros((), device="cuda")
            for idx in order.split(CONFIG["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                residual = head(tx[idx])
                logits = tz[idx] + residual
                terms = weak.focal_terms(cost_adjusted_logits(logits, ty[idx], cost), ty[idx], arm["gamma"])
                if arm["ns_hinge"] > 0:
                    terms = terms + arm["ns_hinge"] * pair_hinge(logits, ty[idx], CONFIG["hinge_margin"])
                penalty = arm["anchor"] * (residual - tres[idx]).square().mean(1)
                loss = ((terms + penalty) * tw[idx] * n).mean()
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite training objective")
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx) / n
            head.eval()
            state = head_state(head, warm)
            values = evaluate_val(validation, state)
            score, safe = selection_score(values), protected_against(values, baselines)
            selectors["protected"].update(epoch, score, safe, (values, state))
            selectors["unconstrained"].update(epoch, score, True, (values, state))
            history.append({"epoch": epoch, "objective": float(total.cpu()), "score": score, "protected": safe,
                            "pooled_weak_recall": pooled_weak_recall(values), "pooled_ns_f1": pooled_ns_f1(values),
                            "ns_confusions": {r: ns_confusions(values[r]["confusion"]) for r in VAL},
                            "accuracy": {r: values[r]["accuracy"] for r in VAL}, "macro_f1": {r: values[r]["macro_f1"] for r in VAL}})
            if epoch % 5 == 0:
                print(json.dumps({"arm": arm["name"], "epoch": epoch, "score": round(score, 5), "protected": safe,
                                  "best_protected": selectors["protected"].best["epoch"],
                                  "seconds": round(time.perf_counter() - start, 1)}), flush=True)
        del tx, tz, ty, tw, tres, head, optimizer
        torch.cuda.empty_cache()
    truths = {r: validation[r]["truth"] for r in VAL}
    selection = {"arm": arm, "boost": report, "test_arrays_read": False, "choices": {}}
    for mode, selector in selectors.items():
        values, state = selector.best["payload"]
        path = directory / (mode + "-head.npz")
        np.savez_compressed(path, **state)
        raw = {"epoch": selector.best["epoch"], "bias": 0., "score": selector.best["score"],
               "protected": protected_against(values, baselines), "validation": values,
               "path": str(path), "sha256": weak.sha256(path)}
        selection["choices"][mode] = raw
        if mode == "protected":
            val_logits = {r: weak.predict(validation[r], state) for r in VAL}
            bias, score, cal_values = fit_calibration(val_logits, truths, baselines)
            selection["choices"]["protected_calibrated"] = {**raw, "bias": bias, "score": score, "validation": cal_values,
                                                             "protected": protected_against(cal_values, baselines)}
    for item in selection["choices"].values():
        v = item["validation"]
        item["pooled_weak_recall"], item["pooled_ns_f1"] = pooled_weak_recall(v), pooled_ns_f1(v)
        item["pooled_ns_confusions"] = ns_confusions(pooled_confusion(v))
    weak.save_once(directory / "history.json", history)
    weak.save_once(directory / "selection.json", selection)
    return selection


# ---------------------------------------------------------------- orchestration
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tests_path():
    return Path(__file__).with_name("test_train_emotion_boundary.py")


def input_paths():
    paths = [OLD / "external-arm-manifest.json", DATA_MANIFEST, OLD_HEAD, WARM_HEAD, WEAK_DIR / "blend/selection.json"]
    paths += [OLD / "features" / (r + s) for r in ("external-arm-100000",) + VAL for s in (".npz", ".json")]
    return paths


def declare():
    if (DEST / "protocol.json").exists():
        raise FileExistsError("Protocol already declared")
    if weak.sha256(WARM_HEAD) != WARM_HEAD_SHA or weak.sha256(weak.SOURCE) != weak.SOURCE_SHA:
        raise ValueError("Warm head or production model differs from trusted bytes")
    protocol = {"declared_at_utc": now(), "config": CONFIG, "plan_sha256": weak.sha256(DEST / "PLAN.md"),
                "script_sha256": weak.sha256(__file__), "tests_sha256": weak.sha256(tests_path()),
                "inputs": {str(p): weak.sha256(p) for p in input_paths()}, "production_sha256": weak.SOURCE_SHA,
                "test_roles_never_read_before_lock": list(TEST),
                "historical_tests": "previously viewed many times; not blind"}
    weak.save_once(DEST / "protocol.json", protocol)
    print(json.dumps({"declared": str(DEST / "protocol.json")}))


def verify_protocol(protocol):
    expected = {str(Path(__file__).resolve()): protocol["script_sha256"], str(tests_path()): protocol["tests_sha256"],
                str(DEST / "PLAN.md"): protocol["plan_sha256"], **protocol["inputs"]}
    for path, digest in expected.items():
        if weak.sha256(path) != digest:
            raise ValueError("Frozen input changed after declaration: " + path)
    if protocol["config"] != json.loads(json.dumps(CONFIG)):
        raise ValueError("Config differs from declared protocol")


def load_training_and_validation(manifest):
    rows = weak.read_json(OLD / "external-arm-manifest.json")["rows"]
    eval_rows = [r for role in VAL + TEST for r in manifest["roles"][role]]
    if len(rows) != 100000 or len({r["hash"] for r in rows}) != len(rows):
        raise ValueError("Expected frozen 100k unique training rows")
    if {r["hash"] for r in rows} & {r["hash"] for r in eval_rows}:
        raise ValueError("Training/evaluation exact image overlap")
    arrays = weak.load_cache(OLD / "features/external-arm-100000.npz", weak.row_digest(rows))
    weak.validate_rows(arrays, rows)
    validation = {r: weak.load_cache(OLD / "features" / (r + ".npz"), weak.row_digest(manifest["roles"][r])) for r in VAL}
    for role, array in validation.items():
        weak.validate_rows(array, manifest["roles"][role])
    return rows, arrays, validation


def choose_winner(selections):
    candidates = [(name, mode, item) for name, sel in selections.items() for mode, item in sel["choices"].items()
                  if mode != "unconstrained" and item["protected"]]
    best = max(candidates, key=lambda c: c[2]["score"])  # max keeps first on ties (arm order)
    return {"arm": best[0], "mode": best[1], "epoch": best[2]["epoch"], "bias": best[2]["bias"], "score": best[2]["score"]}


def gap_analysis(confusion):
    cm = np.asarray(confusion)
    n, correct = cm.sum(), np.trace(cm)
    pairs = [(int(cm[i, j]), CLASSES[i], CLASSES[j]) for i in range(7) for j in range(7) if i != j]
    pairs.sort(reverse=True)
    return {"errors": int(n - correct), "accuracy": float(correct / n),
            "top": [{"truth": t, "predicted": p, "count": c, "accuracy_if_fixed": float((correct + c) / n)} for c, t, p in pairs[:10]],
            "needed_for_90": int(np.ceil(.9 * n - correct))}


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_per_process_memory_fraction(.25)
    protocol = weak.read_json(DEST / "protocol.json")
    verify_protocol(protocol)
    if (DEST / "all-selections-frozen.json").exists():
        raise FileExistsError("Selections already frozen; never rerun after test access")
    manifest = weak.read_json(DATA_MANIFEST)
    rows, arrays, validation = load_training_and_validation(manifest)
    sources = np.array([r["source"] for r in rows])
    warm, old = read_state(WARM_HEAD), read_state(OLD_HEAD)
    baselines = [evaluate_val(validation, warm), evaluate_val(validation, old)]
    reference = weak.read_json(WEAK_DIR / "blend/selection.json")["validation"]
    if any(abs(baselines[0][r]["accuracy"] - reference[r]["accuracy"]) > 1e-12 for r in VAL):
        raise ValueError("Warm-start validation reproduction differs")
    started = now()
    selections = {arm["name"]: train_arm(arm, arrays, sources, validation, warm, baselines) for arm in ARMS}
    winner = choose_winner(selections)
    verify_protocol(protocol)
    boost = {name: sel["boost"] for name, sel in selections.items()}
    weak.save_once(DEST / "boost-counts.json", boost)
    lock = {"frozen_at_utc": now(), "training_started_utc": started, "protocol_sha256": weak.sha256(DEST / "protocol.json"),
            "script_sha256": protocol["script_sha256"], "tests_sha256": protocol["tests_sha256"], "winner": winner,
            "selection_sha256": {n: weak.sha256(DEST / "runs" / n / "selection.json") for n in selections},
            "head_sha256": {n + "/" + m: i["sha256"] for n, s in selections.items() for m, i in s["choices"].items()},
            "biases": {n: s["choices"]["protected_calibrated"]["bias"] for n, s in selections.items()},
            "test_arrays_read": False, "all_planned_arms_complete": True}
    weak.save_once(DEST / "all-selections-frozen.json", lock)
    # ---- Test caches are opened only below this line, exactly once. No selection follows.
    states = {}
    for name, sel in selections.items():
        for mode, item in sel["choices"].items():
            if weak.sha256(item["path"]) != item["sha256"]:
                raise ValueError("Frozen head changed")
            states[name + "/" + mode] = (read_state(item["path"]), item["bias"])
    evaluation, gaps = {}, {}
    for role in TEST:
        cache = weak.load_cache(OLD / "features" / (role + ".npz"), weak.row_digest(manifest["roles"][role]))
        weak.validate_rows(cache, manifest["roles"][role])
        outputs = {"previous_100k": weak.predict(cache, old), "weak_focal_protected": weak.predict(cache, warm)}
        outputs.update({k: apply_bias(weak.predict(cache, s), b) for k, (s, b) in states.items()})
        evaluation[role] = {k: weak.metrics(cache["truth"], z) for k, z in outputs.items()}
        target = DEST / "predictions" / (role + ".npz")
        target.parent.mkdir(exist_ok=True)
        np.savez_compressed(target, truth=cache["truth"], **{k.replace("/", "__"): z for k, z in outputs.items()})
    win_key = winner["arm"] + "/" + winner["mode"]
    gaps = {k: gap_analysis(evaluation["test_fer"][k]["confusion"]) for k in ("weak_focal_protected", win_key)}
    verify_protocol(protocol)
    if weak.sha256(weak.SOURCE) != weak.SOURCE_SHA:
        raise ValueError("Production model changed")
    weak.save_once(DEST / "results.json", {"completed_at_utc": now(), "winner": winner, "lock_sha256": weak.sha256(DEST / "all-selections-frozen.json"),
                                           "validation_baselines": {"weak_focal_protected": baselines[0], "previous_100k": baselines[1]},
                                           "test": evaluation, "fer_gap": gaps, "test_passes": 1,
                                           "production_sha256_after": weak.sha256(weak.SOURCE)})
    weak.save_once(DEST / "SHA256SUMS.json", {str(p.relative_to(DEST)): weak.sha256(p) for p in DEST.rglob("*")
                                              if p.is_file() and p.suffix in (".json", ".npz", ".md")})
    print(json.dumps({"stage": "complete", "winner": winner}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--declare", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    declare() if args.declare else run()
