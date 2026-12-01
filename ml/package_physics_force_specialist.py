"""Package the Wave 1 physics_force specialist (parallelogram + hooke_spring) into backend/models/ with SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "output/wave1-physics-force-20261127"
DST_ROOT = ROOT / "backend/models/physics-force-specialist"
REPORT_PATH = SRC_ROOT / "wave1_report.json"

SUBDIRS = (
    ("universal-v3", SRC_ROOT / "heads/universal-v3"),
    ("dino-candidate", SRC_ROOT / "heads/dino-candidate"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_and_hash_dir(src_dir: Path, dst_dir: Path) -> list[dict[str, Any]]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source directory: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for src_file in sorted(p for p in src_dir.rglob("*") if p.is_file()):
        rel = src_file.relative_to(src_dir)
        dst_file = dst_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        src_hash = sha256_file(src_file)
        dst_hash = sha256_file(dst_file)
        records.append({
            "file": rel.as_posix(),
            "bytes": dst_file.stat().st_size,
            "sha256_source": src_hash,
            "sha256_copy": dst_hash,
            "identical": src_hash == dst_hash,
        })
    return records


def load_benchmarks() -> dict[str, Any]:
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Missing Wave 1 benchmark report: {REPORT_PATH}")
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    by_exp = rep["by_experiment"]
    para_before = by_exp["parallelogram"]["before_deployed_universal"]
    para_after = by_exp["parallelogram"]["after_wave1_heads_viterbi"]
    hooke_before = by_exp["hooke_spring"]["before_deployed_universal"]
    hooke_after = by_exp["hooke_spring"]["after_wave1_heads_thr"]
    for name, row in (
        ("para_after", para_after),
        ("hooke_after", hooke_after),
    ):
        if float(row["window_acc"]) <= 0.0 or float(row["f1@0.25"]) <= 0.0:
            raise ValueError(f"Unexpected non-positive benchmark metrics for {name}: {row}")
    return {
        "parallelogram_blind_3videos": {
            "before_universal": {k: round(float(para_before[k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")},
            "after_viterbi_o1": {k: round(float(para_after[k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")},
            "pull_scale_f1_before": round(float(para_before["per_class_f1"]["pull_scale"]), 6),
            "pull_scale_f1_after": round(float(para_after["per_class_f1"]["pull_scale"]), 6),
        },
        "hooke_spring_blind_3videos": {
            "before_universal": {k: round(float(hooke_before[k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")},
            "after_threshold": {k: round(float(hooke_after[k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")},
            "hang_weight_f1_before": round(float(hooke_before["per_class_f1"]["hang_weight"]), 6),
            "hang_weight_f1_after": round(float(hooke_after["per_class_f1"]["hang_weight"]), 6),
        },
    }


def package() -> dict[str, Any]:
    benchmarks = load_benchmarks()
    stage_root = DST_ROOT.parent / f".{DST_ROOT.name}.staging"
    backup_root = DST_ROOT.parent / f".{DST_ROOT.name}.backup"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    contents: dict[str, Any] = {}
    all_ok = True
    total_files = 0
    for name, src_dir in SUBDIRS:
        files = copy_and_hash_dir(src_dir, stage_root / name)
        all_ok = all_ok and all(f["identical"] for f in files)
        total_files += len(files)
        contents[name] = {
            "source": src_dir.relative_to(ROOT).as_posix(),
            "file_count": len(files),
            "files": files,
        }

    if not all_ok or total_files != 32:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise RuntimeError(f"Staging verification failed: all_ok={all_ok} total_files={total_files}")

    manifest = {
        "model_id": "physics-force-wave1-heads",
        "experiment_types": ["parallelogram", "hooke_spring"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env_var": "LAB_PHYSICS_FORCE_MODEL",
        "enable_value": "wave1_heads",
        "default_value": "universal",
        "serving_config": {
            "action_model": "v3_dino_blend",
            "blend_weight": 0.58,
            "blend_temperature": 0.9,
            "redox_bg_adaptive": False,
            "per_experiment_decoder": {
                "parallelogram": {"temporal_decoder": "viterbi", "viterbi_stay_bonus": 2.0, "viterbi_order_penalty": 1.0},
                "hooke_spring": {"temporal_decoder": "threshold"},
            },
        },
        "benchmarks": benchmarks,
        "total_files": total_files,
        "all_sha256_identical": all_ok,
        "contents": contents,
    }
    (stage_root / "DEPLOYMENT.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if backup_root.exists():
        shutil.rmtree(backup_root)
    try:
        if DST_ROOT.exists():
            DST_ROOT.rename(backup_root)
        stage_root.rename(DST_ROOT)
    except Exception:
        if not DST_ROOT.exists() and backup_root.exists():
            backup_root.rename(DST_ROOT)
        shutil.rmtree(stage_root, ignore_errors=True)
        raise
    else:
        if backup_root.exists():
            shutil.rmtree(backup_root, ignore_errors=True)
    return manifest


def replay_user_parallelogram_case() -> None:
    d = ROOT / "backend/output/experiment-inference/876e2cf8d013499985313b0f724433fe"
    if not d.is_dir():
        print("[Replay] User parallelogram cache dir not found; skipping", flush=True)
        return
    sys.path.insert(0, str(ROOT / "ml"))
    sys.path.insert(0, str(ROOT / "backend"))
    import cv2
    import numpy as np
    import torch
    import experiment_evaluation as ev
    import predict_universal_video as served
    from lab_operation_image_probe import load_backbone
    from real_lab_training import image_views

    dino_p = next((d / "dino_features_pts_v1").glob("*.npz"))
    frames = sorted((d / "frames_5fps_pts_v1").glob("*.jpg"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = load_backbone(served.BACKBONE, device)
    chunks, batch = [], []
    for fp in frames:
        img = cv2.cvtColor(cv2.imread(str(fp)), cv2.COLOR_BGR2RGB)
        batch.append(image_views(img))
        if len(batch) == served.BATCH_FRAMES:
            with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
                enc = backbone(torch.from_numpy(np.concatenate(batch)).to(device)).float().cpu().numpy()
            chunks.append(enc.reshape(len(batch), 1536))
            batch.clear()
    if batch:
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            enc = backbone(torch.from_numpy(np.concatenate(batch)).to(device)).float().cpu().numpy()
        chunks.append(enc.reshape(len(batch), 1536))
    rgb = np.concatenate(chunks).astype(np.float32)
    with np.load(dino_p, allow_pickle=False) as z:
        g, h, p = z["global"].astype(np.float32), z["hand"].astype(np.float32), z["present"].astype(bool)
    proto = ev.build_protocol("parallelogram")
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})

    w1_v3, classes = served.load_members(DST_ROOT / "universal-v3", device)
    p_v3, times = served.classify(rgb, w1_v3, device)
    p_dino = served.predict_dinov2_from_features(g, h, p, times, device, candidate_dir=DST_ROOT / "dino-candidate")
    probs, _ = served.blend_probabilities(p_v3, p_dino, weight_dino=0.58, temperature=0.9, redox_bg_adaptive=False)
    vp = dict(served.VITERBI_GATED_PARAMS, order_penalty=1.0)
    obs = served.recognize(probs, times, classes, allowed, temporal_decoder="viterbi", protocol=proto, viterbi_params=vp)
    res = ev.evaluate_experiment(proto, obs)
    print(f"[Replay] User parallelogram video (876e2cf8) AFTER Wave 1 specialist: {res.get('earnedScore') or res.get('finalScore') or res.get('totalScore')}/{res.get('possibleScore') or res.get('maxScore') or 100}", flush=True)
    for step in res["steps"]:
        dur = sum(float(e["end"]) - float(e["start"]) for e in step.get("evidence", []))
        print(f"  - {step.get('name')}: {step.get('score')}/{step.get('maxScore') or step.get('points')} ({step.get('status')}, dur={dur:.1f}s, segs={len(step.get('evidence', []))})", flush=True)


if __name__ == "__main__":
    m = package()
    print(f"[Package] Published {DST_ROOT} ({m['total_files']} files, sha256_ok={m['all_sha256_identical']})", flush=True)
    replay_user_parallelogram_case()
