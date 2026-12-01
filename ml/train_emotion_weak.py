"""Continue the frozen 100k ViT head with weak-class objectives, in isolation.

Only training/validation caches are opened before every arm's selection is locked.
Historical tests are a fixed comparison, not a new blind evaluation.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "output/emotion-scale-20261026/work"
DEST = ROOT / "output/emotion-weak-20261102"
CLASSES = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
VAL = ("val_fer", "val_raf", "val_expw")
TEST = ("test_fer", "test_raf", "holdout_expw")
CHECKPOINT_SHA = "ebac7a48d0a7f10d21cdb16d84bcc93dfc2aa52a2f8a1cf3b2bcf2b359b417d6"
SOURCE = ROOT / "backend/emotion_danger/emotion/vit_emotion_seven_int8.onnx"
SOURCE_SHA = "76b13e8a0256736450fa006d4dabb59166a26596abe8bb164d0e27f3fd2e26dc"
PREPROCESS = "historical grayscale224/ImageNet: AREA when min>=224 else LINEAR; raw FER48, alignedRAF, existing croppedExpW, detector-cropped CAER only"
ARMS = [
    {"name": "continuation_control", "power": .5, "weak_boost": 1., "gamma": 0., "hard": 1., "anchor": .3},
    {"name": "balanced_ce", "power": 1., "weak_boost": 1., "gamma": 0., "hard": 1., "anchor": .3},
    {"name": "weak_ce", "power": .75, "weak_boost": 1.5, "gamma": 0., "hard": 1., "anchor": .3},
    {"name": "weak_focal", "power": .5, "weak_boost": 1.5, "gamma": 1., "hard": 1., "anchor": .3},
    {"name": "weak_hard_focal", "power": .5, "weak_boost": 1.5, "gamma": 1., "hard": 1.75, "anchor": .3},
]
CONFIG = {
    "seed": 20261102, "epochs": 40, "batch_size": 1024, "lr": .0003,
    "weight_decay": .01, "dropout": .1, "arms": ARMS,
    "initialization": "warm start identical 100k epoch42 head and train-only scaler; frozen FP32 backbone caches",
    "regularization": "0.3 per-sample MSE of residual change from warm-start teacher, weighted separately from focal",
    "hard_mining": "fixed wrong predictions of warm-start model on training labels only; boost true fear/disgust only, not validation/test",
    "selection": "0.7 mean validation macroF1 + 0.3 mean validation fear/disgust recall; every epoch, earliest strict best",
    "protection": "relative to 100k warm start: FER accuracy >=base-.005; other domain accuracy >=base-.01; all domain macroF1 >=base-.01 and neutral recall >=base-.03",
    "candidates": "one protected and one unconstrained weak-score selection per arm; global winners locked by validation only",
    "test_policy": "all five arms and selections locked before loading test arrays; historical fixed tests, no post-test tuning",
    "deployment": "research only; no production files changed", "precision": "FP32",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def row_digest(rows):
    value = json.dumps([{k: r[k] for k in ("id", "truth", "hash")} for r in rows], sort_keys=True)
    return hashlib.sha256(value.encode()).hexdigest()


def verify_frozen_inputs(protocol, script_path=None, tests_path=None):
    script = Path(script_path) if script_path is not None else Path(__file__)
    tests = Path(tests_path) if tests_path is not None else script.with_name("test_train_emotion_weak.py")
    paths = {str(script): protocol["script_sha256"], str(tests): protocol["tests_sha256"], **protocol["inputs"]}
    for path, expected in paths.items():
        if sha256(path) != expected:
            raise ValueError("Training-time frozen input changed: " + path)


def load_cache(path, expected_rows):
    path = Path(path)
    receipt = read_json(path.with_suffix(".json"))
    expected = {"npz_sha256": sha256(path), "row_sha256": expected_rows,
                "checkpoint_sha256": CHECKPOINT_SHA, "precision": "FP32", "preprocess": PREPROCESS}
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Cache provenance mismatch: " + str(path))
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ("features", "logits", "truth")}
    n = receipt["n"]
    if arrays["features"].shape != (n, 384) or arrays["logits"].shape != (n, 7) or arrays["truth"].shape != (n,):
        raise ValueError("Cache shape mismatch")
    if not all(np.isfinite(a).all() for a in arrays.values()) or not np.isin(arrays["truth"], np.arange(7)).all():
        raise ValueError("Invalid cached values")
    return arrays


def sample_weights(truth, sources, power, weak_boost):
    truth, sources = np.asarray(truth), np.asarray(sources)
    if truth.ndim != 1 or sources.shape != truth.shape or len(truth) == 0:
        raise ValueError("Aligned nonempty training rows required")
    if not np.isin(truth, np.arange(7)).all() or not np.isfinite([power, weak_boost]).all() or power < 0 or weak_boost <= 0:
        raise ValueError("Invalid class weights")
    weights = np.zeros(len(truth), dtype=np.float64)
    domains = np.unique(sources)
    for source in domains:
        mask = sources == source
        counts = np.bincount(truth[mask].astype(np.int64), minlength=7)
        if (counts <= 0).any():
            raise ValueError("Every source requires all seven classes")
        local = (mask.sum() / (7 * counts[truth[mask]])) ** power
        local *= np.where(np.isin(truth[mask], [1, 2]), weak_boost, 1.)
        weights[mask] = local / local.sum() / len(domains)
    return weights


def focal_terms(logits, truth, gamma):
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("Nonnegative finite focal gamma required")
    ce = nn.functional.cross_entropy(logits, truth, reduction="none")
    return ce * (-torch.expm1(-ce)).pow(gamma)


def hard_factors(truth, logits, boost):
    return np.where(np.isin(truth, [1, 2]) & (logits.argmax(1) != truth), boost, 1.)


def metrics(truth, logits):
    prediction = logits.argmax(1)
    cm = np.bincount(np.asarray(truth, dtype=np.int64) * 7 + prediction, minlength=49).reshape(7, 7)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(7), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(7), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(7), where=precision + recall > 0)
    return {"n": len(truth), "accuracy": float(tp.sum() / len(truth)), "macro_f1": float(f1.mean()), "confusion": cm.tolist(),
            "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i, c in enumerate(CLASSES)}}


def selection_score(values):
    if set(values) != set(VAL):
        raise ValueError("Only the three validation roles may select a model")
    mf1 = np.mean([values[r]["macro_f1"] for r in VAL])
    weak = np.mean([values[r]["per_class"][c]["recall"] for r in VAL for c in ("fear", "disgust")])
    return float(.7 * mf1 + .3 * weak)


def protected(values, baseline):
    selection_score(values)
    selection_score(baseline)
    return all(values[r]["accuracy"] >= baseline[r]["accuracy"] - (.005 if r == "val_fer" else .01)
               and values[r]["macro_f1"] >= baseline[r]["macro_f1"] - .01
               and values[r]["per_class"]["neutral"]["recall"] >= baseline[r]["per_class"]["neutral"]["recall"] - .03 for r in VAL)


class Head(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.first = nn.Linear(384, 64)
        self.last = nn.Linear(64, 7)
        self.drop = nn.Dropout(CONFIG["dropout"])
        with torch.no_grad():
            for parameter, key in ((self.first.weight, "w1"), (self.first.bias, "b1"), (self.last.weight, "w2"), (self.last.bias, "b2")):
                parameter.copy_(torch.from_numpy(state[key]))

    def forward(self, features):
        return self.last(self.drop(torch.relu(self.first(features))))


def head_state(head, original):
    return {"w1": head.first.weight.detach().cpu().numpy().copy(), "b1": head.first.bias.detach().cpu().numpy().copy(),
            "w2": head.last.weight.detach().cpu().numpy().copy(), "b2": head.last.bias.detach().cpu().numpy().copy(),
            "mean": original["mean"].copy(), "scale": original["scale"].copy()}


def predict(arrays, state):
    x = (arrays["features"] - state["mean"]) / state["scale"]
    return arrays["logits"] + np.maximum(x @ state["w1"].T + state["b1"], 0) @ state["w2"].T + state["b2"]


def validate_rows(arrays, rows):
    if arrays["truth"].tolist() != [r["truth"] for r in rows]:
        raise ValueError("Cache labels or order differ from frozen manifest")


def train_arm(arm, arrays, rows, validation, original, baseline):
    directory = DEST / "runs" / arm["name"]
    directory.mkdir(parents=True, exist_ok=False)
    seed = CONFIG["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    sources = np.array([r["source"] for r in rows])
    teacher = predict(arrays, original)
    weights = sample_weights(arrays["truth"], sources, arm["power"], arm["weak_boost"])
    weights *= hard_factors(arrays["truth"], teacher, arm["hard"])
    # Preserve equal domain mass even after hard-example boosting.
    for source in np.unique(sources):
        mask = sources == source
        weights[mask] /= weights[mask].sum() * len(np.unique(sources))
    x = ((arrays["features"] - original["mean"]) / original["scale"]).astype(np.float32)
    tensors = [torch.as_tensor(a, device="cuda") for a in (x, arrays["logits"].astype(np.float32), arrays["truth"].astype(np.int64), weights.astype(np.float32), (teacher - arrays["logits"]).astype(np.float32))]
    tx, tz, ty, tw, teacher_residual = tensors
    head = Head(original).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    base_score = selection_score(baseline)
    choices = {k: {"epoch": 0, "score": base_score, "validation": baseline, "state": original} for k in ("protected", "weak_priority")}
    history = []
    start = time.perf_counter()
    n = len(rows)
    for epoch in range(1, CONFIG["epochs"] + 1):
        head.train()
        permutation = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(n)
        order = torch.as_tensor(permutation, device="cuda")
        total_loss = torch.zeros((), device="cuda")
        for idx in order.split(CONFIG["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            residual = head(tx[idx])
            terms = focal_terms(tz[idx] + residual, ty[idx], arm["gamma"])
            penalty = arm["anchor"] * (residual - teacher_residual[idx]).square().mean(1)
            loss = ((terms + penalty) * tw[idx] * n).mean()
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite training objective")
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(idx) / n
        head.eval()
        state = head_state(head, original)
        values = {r: metrics(a["truth"], predict(a, state)) for r, a in validation.items()}
        score = selection_score(values)
        safe = protected(values, baseline)
        for mode, eligible in (("protected", safe), ("weak_priority", True)):
            if eligible and score > choices[mode]["score"] + 1e-12:
                choices[mode] = {"epoch": epoch, "score": score, "validation": values, "state": state}
        history.append({"epoch": epoch, "objective": float(total_loss.cpu()), "score": score, "protected": safe, "validation": values})
        if epoch % 10 == 0:
            print(json.dumps({"arm": arm["name"], "epoch": epoch, "protected_epoch": choices["protected"]["epoch"], "weak_epoch": choices["weak_priority"]["epoch"], "seconds": round(time.perf_counter() - start, 2)}), flush=True)
    selection = {"arm": arm, "completed_epochs": CONFIG["epochs"], "test_arrays_read": False,
                 "domain_mass": {str(s): float(weights[sources == s].sum()) for s in np.unique(sources)},
                 "class_weight_mass": {c: float(weights[arrays["truth"] == i].sum()) for i, c in enumerate(CLASSES)}, "choices": {}}
    for mode, item in choices.items():
        path = directory / (mode + "-head.npz")
        np.savez_compressed(path, **item["state"])
        selection["choices"][mode] = {k: v for k, v in item.items() if k != "state"}
        selection["choices"][mode].update(path=str(path), sha256=sha256(path))
    save_once(directory / "history.json", history)
    save_once(directory / "selection.json", selection)
    del tensors, tx, tz, ty, tw, teacher_residual, head, optimizer
    torch.cuda.empty_cache()
    return selection


def run():
    if (DEST / "protocol.json").exists():
        raise FileExistsError("Experiment already declared; never silently overwrite or rerun after test access")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this actual experiment")
    torch.cuda.set_per_process_memory_fraction(.25)
    if sha256(SOURCE) != SOURCE_SHA:
        raise ValueError("Production model differs from trusted baseline")
    rows = read_json(OLD / "external-arm-manifest.json")["rows"]
    manifest_path = ROOT / "output/emotion-expw-full-20261026/work/data-manifest.json"
    manifest = read_json(manifest_path)
    eval_rows = [r for role in VAL + TEST for r in manifest["roles"][role]]
    if len(rows) != 100000 or len({r["id"] for r in rows}) != len(rows) or len({r["hash"] for r in rows}) != len(rows):
        raise ValueError("Expected frozen 100k unique training rows")
    if {r["hash"] for r in rows} & {r["hash"] for r in eval_rows}:
        raise ValueError("Training/evaluation exact image overlap")
    if any(r["original_split"].lower() not in ("train", "training") for r in rows):
        raise ValueError("Training rows must retain official training provenance")
    arrays = load_cache(OLD / "features/external-arm-100000.npz", row_digest(rows))
    validate_rows(arrays, rows)
    validation = {r: load_cache(OLD / "features" / (r + ".npz"), row_digest(manifest["roles"][r])) for r in VAL}
    for role, array in validation.items():
        validate_rows(array, manifest["roles"][role])
    previous = read_json(OLD / "runs/100000/selection.json")
    head_path = OLD / "runs/100000/selected-head.npz"
    if sha256(head_path) != previous["selected_head_sha256"]:
        raise ValueError("Warm-start model bytes differ")
    with np.load(head_path, allow_pickle=False) as archive:
        original = {k: archive[k] for k in archive.files}
    baseline = {r: metrics(a["truth"], predict(a, original)) for r, a in validation.items()}
    if any(abs(baseline[r]["accuracy"] - previous["validation"][r]["accuracy"]) > 1e-12 for r in VAL):
        raise ValueError("Warm-start validation reproduction differs")
    input_paths = [OLD / "external-arm-manifest.json", manifest_path, head_path]
    input_paths += [OLD / "features" / (r + suffix) for r in ("external-arm-100000",) + VAL for suffix in (".npz", ".json")]
    protocol = {"config": CONFIG, "script_sha256": sha256(__file__), "tests_sha256": sha256(Path(__file__).with_name("test_train_emotion_weak.py")),
                "inputs": {str(p): sha256(p) for p in input_paths}, "production_sha256": SOURCE_SHA,
                "runtime": {"python": sys.version, "numpy": np.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)},
                "counts": {s: dict(Counter(CLASSES[r["truth"]] for r in rows if r["source"] == s)) for s in sorted({r["source"] for r in rows})},
                "historical_tests": "Previously viewed; not blind. Only labels/IDs/hashes read for split checks before lock, not test arrays or predictions."}
    save_once(DEST / "protocol.json", protocol)
    selections = {arm["name"]: train_arm(arm, arrays, rows, validation, original, baseline) for arm in ARMS}
    winners = {mode: max(selections, key=lambda name: selections[name]["choices"][mode]["score"]) for mode in ("protected", "weak_priority")}
    verify_frozen_inputs(protocol)
    if sha256(SOURCE) != SOURCE_SHA:
        raise ValueError("Production changed during training")
    lock = {"script_sha256": protocol["script_sha256"], "tests_sha256": protocol["tests_sha256"], "protocol_sha256": sha256(DEST / "protocol.json"), "winners": winners,
            "selection_sha256": {name: sha256(DEST / "runs" / name / "selection.json") for name in selections},
            "test_arrays_read": False, "all_planned_arms_complete": True}
    save_once(DEST / "all-selections-frozen.json", lock)
    # Tests are opened only below this boundary. No optimization/selection follows.
    evaluation = {}
    selected_states = {}
    for name, selection in selections.items():
        if sha256(DEST / "runs" / name / "selection.json") != lock["selection_sha256"][name]:
            raise ValueError("Frozen selection changed")
        for mode, item in selection["choices"].items():
            if sha256(item["path"]) != item["sha256"]:
                raise ValueError("Frozen head changed")
            with np.load(item["path"], allow_pickle=False) as archive:
                selected_states[name + "/" + mode] = {k: archive[k] for k in archive.files}
    for role in TEST:
        cache = load_cache(OLD / "features" / (role + ".npz"), row_digest(manifest["roles"][role]))
        validate_rows(cache, manifest["roles"][role])
        outputs = {"fp32_original": cache["logits"], "previous_100k": predict(cache, original)}
        outputs.update({name: predict(cache, state) for name, state in selected_states.items()})
        evaluation[role] = {name: metrics(cache["truth"], logits) for name, logits in outputs.items()}
        target = DEST / "predictions" / (role + ".npz")
        target.parent.mkdir(exist_ok=True)
        np.savez_compressed(target, truth=cache["truth"], ids=np.array([r["id"] for r in manifest["roles"][role]]), **outputs)
    if sha256(SOURCE) != SOURCE_SHA or sha256(__file__) != lock["script_sha256"]:
        raise ValueError("Production or frozen experiment code changed during execution")
    result = {"winners_by_validation": winners, "validation_baseline": baseline, "selections": selections, "test": evaluation,
              "production_sha256_after": sha256(SOURCE), "test_passes": 1,
              "limitations": ["historical fixed tests not blind", "frozen backbone; head continuation only", "not real camera/video acceptance", "crossdataset/pretraining identity overlap unknown", "no automatic deployment"]}
    save_once(DEST / "results.json", result)
    save_once(DEST / "SHA256SUMS.json", {str(p.relative_to(DEST)): sha256(p) for p in DEST.rglob("*") if p.is_file() and p.suffix in (".json", ".npz")})
    print(json.dumps({"stage": "complete", "winners": winners, "results": str(DEST / "results.json")}), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
