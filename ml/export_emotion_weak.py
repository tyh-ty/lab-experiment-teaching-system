"""Package locked weak-class heads into the unchanged source ViT ONNX graph."""
from __future__ import annotations

import sys


import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

import train_emotion_weak as weak

SHAPES = {"w1": (64, 384), "b1": (64,), "w2": (7, 64), "b2": (7,), "mean": (384,), "scale": (384,)}


def replace_head(model, state):
    if set(state) != set(SHAPES):
        raise ValueError("Exactly the six residual-head tensors are required")
    hidden = state["b1"].size
    if hidden not in (64, 128):
        raise ValueError("Only original64 or merged128 hidden units are supported")
    target_shapes = {**SHAPES, "w1": (hidden, 384), "b1": (hidden,), "w2": (7, hidden)}
    for key, shape in target_shapes.items():
        if state[key].shape != shape or state[key].dtype != np.float32 or not np.isfinite(state[key]).all():
            raise ValueError("Invalid FP32 head tensor: " + key)
    if (state["scale"] <= 0).any():
        raise ValueError("Scaler must be strictly positive")
    matches = {key: [i for i, tensor in enumerate(model.graph.initializer) if tensor.name == key] for key in SHAPES}
    if any(len(indices) != 1 for indices in matches.values()):
        raise ValueError("Source graph must have each head initializer exactly once")
    for key, indices in matches.items():
        index = indices[0]
        if tuple(model.graph.initializer[index].dims) != SHAPES[key]:
            raise ValueError("Source graph head shape differs")
    for key, indices in matches.items():
        model.graph.initializer[indices[0]].CopyFrom(numpy_helper.from_array(state[key], key))


def run():
    result = weak.read_json(weak.DEST / "results.json")
    protocol = weak.read_json(weak.DEST / "protocol.json")
    weak.verify_frozen_inputs(protocol)
    lock = weak.read_json(weak.DEST / "all-selections-frozen.json")
    if result["winners_by_validation"] != lock["winners"] or weak.sha256(weak.DEST / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError("Validation-only winner lock differs")
    source = weak.OLD / "runs/100000/full-fp32-candidate.onnx"
    previous = weak.read_json(weak.OLD.parent / "results.json")
    if weak.sha256(source) != previous["exports"]["100000"]["sha256"]:
        raise ValueError("Trusted baseline ONNX changed")
    # Reuse the historical image loader read-only; its dependencies stay isolated.
    sys.path.insert(0, str(weak.OLD))
    import scale_train as original
    manifest = original.data.old_manifest()
    store = original.ImageStore()
    validation = {role: weak.load_cache(weak.OLD / "features" / (role + ".npz"), weak.row_digest(manifest["roles"][role])) for role in weak.VAL}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    directory = weak.DEST / "exports"
    directory.mkdir(exist_ok=False)
    reports = {}
    package = []
    for mode, name in lock["winners"].items():
        selected_path = weak.DEST / "runs" / name / "selection.json"
        if weak.sha256(selected_path) != lock["selection_sha256"][name]:
            raise ValueError("Selection changed before packaging")
        item = weak.read_json(selected_path)["choices"][mode]
        if item["epoch"] == 0:
            reports[mode] = {"arm": name, "epoch": 0, "path": str(source), "sha256": weak.sha256(source), "status": "fallback to unchanged previous100k graph"}
        else:
            package.append((mode, name, item))
    blend_path = weak.DEST / "blend/selection.json"
    if blend_path.exists():
        blend_result = weak.read_json(weak.DEST / "blend/results.json")
        if weak.sha256(blend_path) != blend_result["selection_sha256"]:
            raise ValueError("Frozen blend selection changed")
        item = weak.read_json(blend_path)
        package.append(("protected_blend", item["arm"], item))
    for mode, name, item in package:
        if weak.sha256(item["path"]) != item["sha256"]:
            raise ValueError("Selected head changed before packaging")
        with np.load(item["path"], allow_pickle=False) as archive:
            state = {k: archive[k] for k in archive.files}
        model = onnx.load(source)
        before = {tensor.name: tensor.SerializeToString() for tensor in model.graph.initializer if tensor.name not in SHAPES}
        replace_head(model, state)
        after = {tensor.name: tensor.SerializeToString() for tensor in model.graph.initializer if tensor.name not in SHAPES}
        if before != after:
            raise ValueError("Backbone changed while replacing head")
        onnx.checker.check_model(model)
        path = directory / (mode + "-fp32.onnx")
        with path.open("xb") as stream:
            stream.write(model.SerializeToString())
        del model, before, after
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        if [i.name for i in session.get_inputs()] != ["input"] or [i.name for i in session.get_outputs()] != ["logits"]:
            raise ValueError("Packaged model IO contract differs")
        checks = []
        for role in weak.VAL:
            for i, row in enumerate(original.eval_rows(role, manifest)[:14]):
                image = original.preprocess(store.image(row))[None]
                actual = session.run(["logits"], {"input": image})[0]
                arrays = {k: v[i:i + 1] for k, v in validation[role].items()}
                expected = weak.predict(arrays, state)
                if not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=3e-4, rtol=3e-4):
                    raise ValueError("FATAL real-image ONNX/cache parity mismatch")
                checks.append({"role": role, "id": row["id"], "max_error": float(np.abs(actual - expected).max()), "top1_agree": bool(actual.argmax() == expected.argmax())})
        report = {"arm": name, "mode": mode, "epoch": item["epoch"], "alpha": item.get("alpha", 1.), "path": str(path), "sha256": weak.sha256(path), "bytes": path.stat().st_size,
                  "n_real_validation_images": len(checks), "max_error": max(c["max_error"] for c in checks), "all_top1_agree": all(c["top1_agree"] for c in checks),
                  "backbone_initializers_unchanged": True, "onnxruntime": ort.__version__, "checks": checks}
        weak.save_once(directory / (mode + "-parity.json"), report)
        reports[mode] = report
        del session
        print(mode, name, item["epoch"], report["max_error"], flush=True)
    if weak.sha256(weak.SOURCE) != weak.SOURCE_SHA:
        raise ValueError("Production changed")
    weak.save_once(directory / "exports.json", reports)


if __name__ == "__main__":
    run()
