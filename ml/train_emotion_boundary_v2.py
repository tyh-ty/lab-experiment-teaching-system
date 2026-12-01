"""Round 2 of the neutral/sadness boundary experiment: single-baseline, sample-size-aware guards.

Stages (each writes write-once files under output/emotion-boundary-v2-20261102-claude):
  --draft-rule      freeze the revised selection rule (rule-draft.json) before any check or training
  --deadlock-check  replay round-1 arms deterministically, VALIDATION ONLY, and count how many
                    round-1 epochs the new rule would accept (deadlock-check.json)
  --declare         write protocol.json (script/test/input/plan/rule/deadlock hashes, UTC time)
  --run             train <=5 arms, select on validation, fit the gated neutral<->sadness correction
                    on validation, freeze all selections, then open the three test caches once.

Reuses data loading, provenance checks, weighting, losses and the head from round 1
(train_emotion_boundary) and train_emotion_weak; neither is modified.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_emotion_weak as weak  # noqa: E402
import train_emotion_boundary as r1  # noqa: E402

ROOT = weak.ROOT
OLD = weak.OLD
CLASSES = weak.CLASSES
VAL = weak.VAL
TEST = weak.TEST
DEST = ROOT / "output/emotion-boundary-v2-20261102-claude"
R1_DEST = r1.DEST
NEUTRAL, SADNESS, FEAR, DISGUST = r1.NEUTRAL, r1.SADNESS, r1.FEAR, r1.DISGUST
WEAK_CLASSES = (FEAR, DISGUST)
EPS = 1e-12

GUARDS = {
    "accuracy_drop": {"val_fer": .005, "val_raf": .01, "val_expw": .01},
    "pooled_macro_f1_drop": .005,
    "pooled_neutral_recall_drop": .03,
    "pooled_sadness_recall_drop": .03,
    "class_recall": {"z": 1.96, "min_images": 2, "small_n": 30, "small_n_max_images": 2,
                     "form": "per domain and class: correct >= base_correct - allowed; allowed = 2 images if support < 30, "
                             "else max(2, ceil(1.96*sqrt(n*p0*(1-p0))))"},
}
SCORE_WEIGHTS = {"pooled_macro_f1": .5, "pooled_weak_recall": .25, "pooled_ns_f1": .25}
K_CONSECUTIVE = 3
PAIR_GRID = tuple(round(float(b), 2) for b in np.arange(-1.0, 1.0001, .05))
PAIR = {"grid": [PAIR_GRID[0], PAIR_GRID[-1], .05], "objective": "pooled neutral/sadness mean F1", "min_gain": .002,
        "gate": "only rows whose top-2 classes are exactly {neutral, sadness}; sadness logit += b",
        "constraint": "all guards vs the start head must pass at the chosen b", "tie": "smallest |b|, then smaller b"}
RULE = {"baseline": "single: round-1 start head (weak_focal protected blend, sha " + r1.WARM_HEAD_SHA + ")",
        "guards": GUARDS, "score_weights": SCORE_WEIGHTS, "k_consecutive": K_CONSECUTIVE,
        "acceptance": "epoch e accepted iff epochs e-2..e all pass every guard and each has score > baseline score",
        "arm_choice": "highest-score accepted epoch (earliest on ties); else fall back to the start head",
        "fer_macro_f1": "reported reference only, not a gate", "pairwise_correction": PAIR}

BASE_ARM = r1.BASE_ARM
ARMS = [
    {**BASE_ARM, "name": "cap_control"},
    {**BASE_ARM, "name": "ns_margin", "ns_margin": .5},
    {**BASE_ARM, "name": "ns_pair_hinge", "ns_mine": 1.25, "ns_hinge": .5},
    {**BASE_ARM, "name": "ns_margin_strong", "ns_margin": 1.0, "ns_mine": 1.25},
    {**BASE_ARM, "name": "pairwise_only", "train": False},
]
TRAIN_KEYS = ("seed", "epochs", "batch_size", "lr", "weight_decay", "dropout", "hinge_margin", "ns_boundary_gap", "ns_mass_cap")
CONFIG = {**{k: r1.CONFIG[k] for k in TRAIN_KEYS}, "arms": ARMS, "rule": RULE,
          "warm_start": r1.WARM_HEAD_SHA, "precision": "FP32", "deployment": "research only; no production files changed"}


# ---------------------------------------------------------------- pooled metrics
def check_roles(values):
    if set(values) != set(VAL):
        raise ValueError("Only the three validation roles may be used for selection or guards")


def pooled_confusion(values):
    check_roles(values)
    return np.sum([np.asarray(values[r]["confusion"], dtype=np.int64) for r in VAL], axis=0)


def cm_stats(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(7), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(7), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(7), where=precision + recall > 0)
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "precision": precision, "recall": recall, "f1": f1, "support": support}


def pooled_weak_recall(cm):
    cm = np.asarray(cm)
    return float(sum(cm[c, c] for c in WEAK_CLASSES) / sum(cm[c].sum() for c in WEAK_CLASSES))


def pooled_ns_f1(cm):
    f1 = cm_stats(cm)["f1"]
    return float((f1[NEUTRAL] + f1[SADNESS]) / 2)


def selection_score(values):
    cm = pooled_confusion(values)
    return float(SCORE_WEIGHTS["pooled_macro_f1"] * cm_stats(cm)["macro_f1"]
                 + SCORE_WEIGHTS["pooled_weak_recall"] * pooled_weak_recall(cm)
                 + SCORE_WEIGHTS["pooled_ns_f1"] * pooled_ns_f1(cm))


def summary(values):
    cm = pooled_confusion(values)
    st = cm_stats(cm)
    return {"score": selection_score(values), "pooled_macro_f1": st["macro_f1"], "pooled_accuracy": st["accuracy"],
            "pooled_weak_recall": pooled_weak_recall(cm), "pooled_ns_f1": pooled_ns_f1(cm),
            "pooled_neutral_recall": float(st["recall"][NEUTRAL]), "pooled_sadness_recall": float(st["recall"][SADNESS]),
            "pooled_ns_confusions": r1.ns_confusions(cm),
            "accuracy": {r: values[r]["accuracy"] for r in VAL},
            "fer_macro_f1_reference": values["val_fer"]["macro_f1"],
            "macro_f1": {r: values[r]["macro_f1"] for r in VAL}}


# ---------------------------------------------------------------- guards
def allowed_drop(n, p0):
    """Images a class may lose before the drop exceeds binomial sampling noise (95%)."""
    rule = GUARDS["class_recall"]
    if n <= 0:
        return 0
    if n < rule["small_n"]:
        return int(rule["small_n_max_images"])
    sd = math.sqrt(n * p0 * (1 - p0))
    return int(max(rule["min_images"], math.ceil(rule["z"] * sd - 1e-9)))


def guard_report(values, baseline):
    check_roles(values)
    check_roles(baseline)
    checks = []

    def add(name, value, limit):
        checks.append({"name": name, "value": float(value), "limit": float(limit), "passed": bool(value >= limit - EPS)})

    for r in VAL:
        add("accuracy/" + r, values[r]["accuracy"], baseline[r]["accuracy"] - GUARDS["accuracy_drop"][r])
    cand, base = cm_stats(pooled_confusion(values)), cm_stats(pooled_confusion(baseline))
    add("pooled_macro_f1", cand["macro_f1"], base["macro_f1"] - GUARDS["pooled_macro_f1_drop"])
    add("pooled_neutral_recall", cand["recall"][NEUTRAL], base["recall"][NEUTRAL] - GUARDS["pooled_neutral_recall_drop"])
    add("pooled_sadness_recall", cand["recall"][SADNESS], base["recall"][SADNESS] - GUARDS["pooled_sadness_recall_drop"])
    for r in VAL:
        cm_c, cm_b = np.asarray(values[r]["confusion"]), np.asarray(baseline[r]["confusion"])
        for c in range(7):
            n = int(cm_b[c].sum())
            if int(cm_c[c].sum()) != n:
                raise ValueError("Candidate and baseline supports differ")
            base_correct = int(cm_b[c, c])
            add("class_correct/" + r + "/" + CLASSES[c], cm_c[c, c], base_correct - allowed_drop(n, base_correct / n if n else 0.))
    failed = [c["name"] for c in checks if not c["passed"]]
    return {"passed": not failed, "failed": failed, "checks": checks}


def accepted_flags(eligible, k=K_CONSECUTIVE):
    """eligible[i] = passes guards and beats baseline at epoch i+1; accepted iff the last k are all eligible."""
    if k < 1:
        raise ValueError("K must be positive")
    out, streak = [], 0
    for flag in eligible:
        streak = streak + 1 if flag else 0
        out.append(streak >= k)
    return out


def choose_epoch(history, k=K_CONSECUTIVE):
    flags = accepted_flags([h["eligible"] for h in history], k)
    accepted = [h for h, ok in zip(history, flags) if ok]
    if not accepted:
        return None
    return max(accepted, key=lambda h: (h["score"], -h["epoch"]))["epoch"]


# ---------------------------------------------------------------- pairwise neutral<->sadness correction
def ns_gate(logits):
    top2 = np.argsort(-np.asarray(logits), axis=1, kind="stable")[:, :2]
    return ((top2[:, 0] == NEUTRAL) & (top2[:, 1] == SADNESS)) | ((top2[:, 0] == SADNESS) & (top2[:, 1] == NEUTRAL))


def pairwise_correct(logits, bias):
    out = np.array(logits, dtype=np.float64, copy=True)
    if bias:
        out[ns_gate(logits), SADNESS] += bias
    return out


def fit_pairwise(val_logits, truths, baseline):
    """Pick b on validation only. Returns (bias, objective_at_b, objective_at_0, values_at_b)."""
    check_roles(val_logits)
    check_roles(truths)

    def evaluate(b):
        values = {r: weak.metrics(truths[r], pairwise_correct(val_logits[r], b)) for r in VAL}
        return pooled_ns_f1(pooled_confusion(values)), values

    zero_obj, zero_values = evaluate(0.)
    best = (0., zero_obj, zero_values)
    for b in sorted(PAIR_GRID, key=lambda v: (abs(v), v)):
        obj, values = evaluate(b)
        if obj > best[1] + EPS and guard_report(values, baseline)["passed"]:
            best = (b, obj, values)
    if best[1] < zero_obj + PAIR["min_gain"]:
        return 0., zero_obj, zero_obj, zero_values
    return best[0], best[1], zero_obj, best[2]


def ns_detail(values_by_role):
    out = {}
    for r, v in values_by_role.items():
        pc = v["per_class"]
        out[r] = {c: {"recall": pc[c]["recall"], "precision": pc[c]["precision"]} for c in ("neutral", "sadness", "fear", "disgust")}
        out[r].update(r1.ns_confusions(v["confusion"]))
    return out


# ---------------------------------------------------------------- training (identical math/order to round 1)
def train_epochs(arm, arrays, sources, warm, on_epoch):
    seed = CONFIG["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    teacher = weak.predict(arrays, warm)
    weights, report = r1.build_weights(arm, arrays, sources, teacher)
    if not arm["train"]:
        return report
    x = ((arrays["features"] - warm["mean"]) / warm["scale"]).astype(np.float32)
    tx, tz, ty, tw, tres = [torch.as_tensor(a, device="cuda") for a in (
        x, arrays["logits"].astype(np.float32), arrays["truth"].astype(np.int64), weights.astype(np.float32),
        (teacher - arrays["logits"]).astype(np.float32))]
    head = r1.Head(warm, CONFIG["dropout"]).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    cost = r1.margin_matrix(arm["ns_margin"])
    n = len(sources)
    for epoch in range(1, CONFIG["epochs"] + 1):
        head.train()
        order = torch.as_tensor(np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(n), device="cuda")
        total = torch.zeros((), device="cuda")
        for idx in order.split(CONFIG["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            residual = head(tx[idx])
            logits = tz[idx] + residual
            terms = weak.focal_terms(r1.cost_adjusted_logits(logits, ty[idx], cost), ty[idx], arm["gamma"])
            if arm["ns_hinge"] > 0:
                terms = terms + arm["ns_hinge"] * r1.pair_hinge(logits, ty[idx], CONFIG["hinge_margin"])
            penalty = arm["anchor"] * (residual - tres[idx]).square().mean(1)
            loss = ((terms + penalty) * tw[idx] * n).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite training objective")
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx) / n
        head.eval()
        on_epoch(epoch, float(total.cpu()), r1.head_state(head, warm))
    del tx, tz, ty, tw, tres, head, optimizer
    torch.cuda.empty_cache()
    return report


def epoch_record(epoch, objective, values, baseline, base_score):
    guards = guard_report(values, baseline)
    s = summary(values)
    return {"epoch": epoch, "objective": objective, **s, "beats_baseline": s["score"] > base_score + EPS,
            "guards_passed": guards["passed"], "failed_guards": guards["failed"],
            "eligible": guards["passed"] and s["score"] > base_score + EPS,
            "ns_by_domain": ns_detail(values)}


# ---------------------------------------------------------------- environment / provenance
def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tests_path():
    return Path(__file__).with_name("test_train_emotion_boundary_v2.py")


def setup_torch():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_per_process_memory_fraction(.25)


def round1_paths():
    paths = [Path(r1.__file__).resolve(), R1_DEST / "protocol.json"]
    for arm in r1.ARMS:
        if arm["train"]:
            paths += [R1_DEST / "runs" / arm["name"] / f for f in ("history.json", "selection.json", "unconstrained-head.npz")]
    return paths


def input_paths():
    return r1.input_paths() + round1_paths()


def load_everything():
    manifest = weak.read_json(r1.DATA_MANIFEST)
    rows, arrays, validation = r1.load_training_and_validation(manifest)
    sources = np.array([r["source"] for r in rows])
    if weak.sha256(r1.WARM_HEAD) != r1.WARM_HEAD_SHA or weak.sha256(weak.SOURCE) != weak.SOURCE_SHA:
        raise ValueError("Warm head or production model differs from trusted bytes")
    warm = r1.read_state(r1.WARM_HEAD)
    baseline = r1.evaluate_val(validation, warm)
    reference = weak.read_json(r1.WEAK_DIR / "blend/selection.json")["validation"]
    if any(abs(baseline[r]["accuracy"] - reference[r]["accuracy"]) > 1e-12 for r in VAL):
        raise ValueError("Warm-start validation reproduction differs")
    return manifest, arrays, sources, validation, warm, baseline


# ---------------------------------------------------------------- stages
def draft_rule():
    weak.save_once(DEST / "rule-draft.json", {"written_at_utc": now(), "rule": RULE, "arms": ARMS,
                                              "script_sha256_at_draft": weak.sha256(__file__),
                                              "tests_sha256_at_draft": weak.sha256(tests_path()),
                                              "motivation": "round 1 found every epoch blocked by FER-val macro-F1 vs 100k head "
                                                            "(16 disgust images); round-1 tests were already opened, so round 2 "
                                                            "is not an unbiased test"})
    print(json.dumps({"rule_draft": str(DEST / "rule-draft.json")}))


def deadlock_check():
    if not (DEST / "rule-draft.json").exists():
        raise FileNotFoundError("Draft the rule first")
    if weak.read_json(DEST / "rule-draft.json")["rule"] != json.loads(json.dumps(RULE)):
        raise ValueError("Rule differs from drafted rule; record an adjustment instead")
    setup_torch()
    _, arrays, sources, validation, warm, baseline = load_everything()
    base_score = selection_score(baseline)
    arms_out, started = {}, now()
    for arm in r1.ARMS:
        if not arm["train"]:
            continue
        old_hist = weak.read_json(R1_DEST / "runs" / arm["name"] / "history.json")
        old_sel = weak.read_json(R1_DEST / "runs" / arm["name"] / "selection.json")["choices"]["unconstrained"]
        saved = r1.read_state(old_sel["path"])
        records, max_dev, saved_match = [], 0., None

        def on_epoch(epoch, objective, state):
            nonlocal max_dev, saved_match
            values = r1.evaluate_val(validation, state)
            max_dev = max(max_dev, abs(r1.selection_score(values) - old_hist[epoch - 1]["score"]))
            if epoch == old_sel["epoch"]:
                saved_match = all(np.array_equal(state[k], saved[k]) for k in ("w1", "b1", "w2", "b2"))
            rec = epoch_record(epoch, objective, values, baseline, base_score)
            rec.pop("ns_by_domain")
            records.append(rec)

        train_epochs(arm, arrays, sources, warm, on_epoch)
        flags = accepted_flags([r["eligible"] for r in records])
        for rec, ok in zip(records, flags):
            rec["accepted_k3"] = ok
        saved_values = r1.evaluate_val(validation, saved)
        saved_guard = guard_report(saved_values, baseline)
        blockers = {}
        for rec in records:
            for name in rec["failed_guards"]:
                blockers[name] = blockers.get(name, 0) + 1
        arms_out[arm["name"]] = {
            "replay_max_abs_round1_score_deviation": max_dev, "replay_reproduces_round1": max_dev < 1e-9,
            "saved_unconstrained_epoch": old_sel["epoch"], "saved_unconstrained_bytes_reproduced": saved_match,
            "saved_unconstrained_head": {"sha256": weak.sha256(old_sel["path"]), "guards_passed": saved_guard["passed"],
                                         "failed_guards": saved_guard["failed"], **summary(saved_values)},
            "epochs_passing_guards": sum(r["guards_passed"] for r in records),
            "epochs_beating_baseline": sum(r["beats_baseline"] for r in records),
            "epochs_eligible": sum(r["eligible"] for r in records),
            "epochs_accepted_k3": sum(flags), "would_select_epoch": choose_epoch(records),
            "guard_failure_counts": blockers, "epochs": records}
        print(json.dumps({"arm": arm["name"], "accepted": sum(flags), "eligible": arms_out[arm["name"]]["epochs_eligible"],
                          "guards_ok": arms_out[arm["name"]]["epochs_passing_guards"], "dev": max_dev}), flush=True)
    total = sum(a["epochs_accepted_k3"] for a in arms_out.values())
    weak.save_once(DEST / "deadlock-check.json", {
        "started_utc": started, "completed_utc": now(), "data_used": "training + validation caches only; no test cache opened",
        "baseline_summary": summary(baseline), "baseline_score": base_score, "rule": RULE,
        "script_sha256_at_check": weak.sha256(__file__), "rule_draft_sha256": weak.sha256(DEST / "rule-draft.json"),
        "round1_epochs_checked": sum(len(a["epochs"]) for a in arms_out.values()),
        "round1_epochs_accepted_k3": total, "deadlocked": total == 0, "arms": arms_out})
    print(json.dumps({"deadlock_check": str(DEST / "deadlock-check.json"), "accepted_total": total}))


def declare():
    if (DEST / "protocol.json").exists():
        raise FileExistsError("Protocol already declared")
    check = weak.read_json(DEST / "deadlock-check.json")
    if check["deadlocked"]:
        raise ValueError("Rule still deadlocked on round-1 validation; adjust and document before declaring")
    if check["rule"] != json.loads(json.dumps(RULE)):
        raise ValueError("Rule changed after the deadlock check")
    protocol = {"declared_at_utc": now(), "config": CONFIG, "plan_sha256": weak.sha256(DEST / "PLAN.md"),
                "script_sha256": weak.sha256(__file__), "tests_sha256": weak.sha256(tests_path()),
                "rule_draft_sha256": weak.sha256(DEST / "rule-draft.json"),
                "deadlock_check_sha256": weak.sha256(DEST / "deadlock-check.json"),
                "inputs": {str(p): weak.sha256(p) for p in input_paths()}, "production_sha256": weak.SOURCE_SHA,
                "test_roles_never_read_before_lock": list(TEST),
                "disclosure": "rule change motivated by round 1 whose tests were opened; round 2 is not an unbiased test; "
                              "only validation drives choices"}
    weak.save_once(DEST / "protocol.json", protocol)
    print(json.dumps({"declared": str(DEST / "protocol.json")}))


def verify_protocol(protocol):
    expected = {str(Path(__file__).resolve()): protocol["script_sha256"], str(tests_path()): protocol["tests_sha256"],
                str(DEST / "PLAN.md"): protocol["plan_sha256"], str(DEST / "rule-draft.json"): protocol["rule_draft_sha256"],
                str(DEST / "deadlock-check.json"): protocol["deadlock_check_sha256"], **protocol["inputs"]}
    for path, digest in expected.items():
        if weak.sha256(path) != digest:
            raise ValueError("Frozen input changed after declaration: " + path)
    if protocol["config"] != json.loads(json.dumps(CONFIG)):
        raise ValueError("Config differs from declared protocol")


def run_arm(arm, arrays, sources, validation, warm, baseline, base_score):
    directory = DEST / "runs" / arm["name"]
    directory.mkdir(parents=True, exist_ok=False)
    history, states = [], {0: warm}

    def on_epoch(epoch, objective, state):
        history.append(epoch_record(epoch, objective, r1.evaluate_val(validation, state), baseline, base_score))
        states[epoch] = state
        if epoch % 5 == 0:
            print(json.dumps({"arm": arm["name"], "epoch": epoch, "score": round(history[-1]["score"], 5),
                              "guards": history[-1]["guards_passed"], "failed": history[-1]["failed_guards"][:3]}), flush=True)

    report = train_epochs(arm, arrays, sources, warm, on_epoch)
    for rec, ok in zip(history, accepted_flags([h["eligible"] for h in history])):
        rec["accepted_k3"] = ok
    epoch = choose_epoch(history) or 0
    state = states[epoch]
    path = directory / "selected-head.npz"
    np.savez_compressed(path, **state)
    values = r1.evaluate_val(validation, state)
    val_logits = {r: weak.predict(validation[r], state) for r in VAL}
    truths = {r: validation[r]["truth"] for r in VAL}
    bias, obj_b, obj_0, cal_values = fit_pairwise(val_logits, truths, baseline)
    raw_guard, cal_guard = guard_report(values, baseline), guard_report(cal_values, baseline)
    selection = {"arm": arm, "boost": report, "test_arrays_read": False, "selected_epoch": epoch,
                 "fell_back_to_start": epoch == 0, "path": str(path), "sha256": weak.sha256(path),
                 "raw": {"eligible": epoch > 0, **summary(values), "guards_passed": raw_guard["passed"],
                         "failed_guards": raw_guard["failed"], "ns_by_domain": ns_detail(values)},
                 "pairwise": {"bias": bias, "objective_at_bias": obj_b, "objective_at_zero": obj_0,
                              "eligible": bias != 0. and cal_guard["passed"], **summary(cal_values),
                              "guards_passed": cal_guard["passed"], "failed_guards": cal_guard["failed"],
                              "gated_rows": {r: int(ns_gate(val_logits[r]).sum()) for r in VAL},
                              "ns_by_domain": ns_detail(cal_values)}}
    weak.save_once(directory / "history.json", history)
    weak.save_once(directory / "selection.json", selection)
    return selection


def choose_winner(selections, base_score):
    candidates = [("start", "raw", base_score)]
    for name, sel in selections.items():
        for mode in ("raw", "pairwise"):
            if sel[mode]["eligible"]:
                candidates.append((name, mode, sel[mode]["score"]))
    best = candidates[0]
    for c in candidates[1:]:
        if c[2] > best[2] + EPS:
            best = c
    return {"arm": best[0], "mode": best[1], "score": best[2], "eligible_candidates": [c[:2] for c in candidates]}


def run():
    setup_torch()
    protocol = weak.read_json(DEST / "protocol.json")
    verify_protocol(protocol)
    if (DEST / "all-selections-frozen.json").exists():
        raise FileExistsError("Selections already frozen; never rerun after test access")
    manifest, arrays, sources, validation, warm, baseline = load_everything()
    base_score, started = selection_score(baseline), now()
    selections = {arm["name"]: run_arm(arm, arrays, sources, validation, warm, baseline, base_score) for arm in ARMS}
    winner = choose_winner(selections, base_score)
    verify_protocol(protocol)
    weak.save_once(DEST / "boost-counts.json", {n: s["boost"] for n, s in selections.items()})
    lock = {"frozen_at_utc": now(), "training_started_utc": started, "protocol_sha256": weak.sha256(DEST / "protocol.json"),
            "script_sha256": protocol["script_sha256"], "tests_sha256": protocol["tests_sha256"], "winner": winner,
            "baseline_score": base_score,
            "selection_sha256": {n: weak.sha256(DEST / "runs" / n / "selection.json") for n in selections},
            "head_sha256": {n: s["sha256"] for n, s in selections.items()},
            "selected_epochs": {n: s["selected_epoch"] for n, s in selections.items()},
            "pairwise_bias": {n: s["pairwise"]["bias"] for n, s in selections.items()},
            "test_arrays_read": False, "all_planned_arms_complete": True}
    weak.save_once(DEST / "all-selections-frozen.json", lock)
    # ---- Test caches are opened only below this line, exactly once. No selection or tuning follows.
    states = {}
    for name, sel in selections.items():
        if weak.sha256(sel["path"]) != sel["sha256"]:
            raise ValueError("Frozen head changed")
        states[name] = (r1.read_state(sel["path"]), sel["pairwise"]["bias"])
    old = r1.read_state(r1.OLD_HEAD)
    evaluation = {}
    for role in TEST:
        cache = weak.load_cache(OLD / "features" / (role + ".npz"), weak.row_digest(manifest["roles"][role]))
        weak.validate_rows(cache, manifest["roles"][role])
        start_logits = weak.predict(cache, warm)
        outputs = {"previous_100k": weak.predict(cache, old), "start/raw": start_logits}
        for name, (state, bias) in states.items():
            z = weak.predict(cache, state)
            outputs[name + "/raw"] = z
            outputs[name + "/pairwise"] = pairwise_correct(z, bias)
        evaluation[role] = {k: weak.metrics(cache["truth"], z) for k, z in outputs.items()}
        target = DEST / "predictions" / (role + ".npz")
        target.parent.mkdir(exist_ok=True)
        np.savez_compressed(target, truth=cache["truth"], **{k.replace("/", "__"): z for k, z in outputs.items()})
    win_key = winner["arm"] + "/" + winner["mode"]
    gap_keys = sorted({"start/raw", win_key})
    gaps = {k: r1.gap_analysis(evaluation["test_fer"][k]["confusion"]) for k in gap_keys}
    verify_protocol(protocol)
    if weak.sha256(weak.SOURCE) != weak.SOURCE_SHA:
        raise ValueError("Production model changed")
    weak.save_once(DEST / "results.json", {
        "completed_at_utc": now(), "winner": winner, "lock_sha256": weak.sha256(DEST / "all-selections-frozen.json"),
        "validation_baseline": {"summary": summary(baseline), "ns_by_domain": ns_detail(baseline)},
        "test": evaluation, "test_ns_by_domain": {k: ns_detail({r: evaluation[r][k] for r in TEST}) for k in evaluation["test_fer"]},
        "fer_gap": gaps, "test_passes": 1, "production_sha256_after": weak.sha256(weak.SOURCE),
        "disclosure": protocol["disclosure"]})
    print(json.dumps({"stage": "complete", "winner": winner}), flush=True)


def write_sums():
    weak.save_once(DEST / "SHA256SUMS.json", {str(p.relative_to(DEST)): weak.sha256(p) for p in sorted(DEST.rglob("*"))
                                              if p.is_file() and p.name != "SHA256SUMS.json"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("--draft-rule", "--deadlock-check", "--declare", "--run", "--sums"):
        group.add_argument(flag, action="store_true")
    args = parser.parse_args()
    {"draft_rule": draft_rule, "deadlock_check": deadlock_check, "declare": declare, "run": run, "sums": write_sums}[
        next(k for k, v in vars(args).items() if v)]()
