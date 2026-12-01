"""Atomically package Unified Universal v4.2 into backend/models/universal-v4/ with SHA-256 manifest & serving parity check."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

SRC_ROOT = ROOT / "output/universal-v4.3-20261128"
DST_ROOT = ROOT / "backend/models/universal-v4"
REPORT_PATH = SRC_ROOT / "universal_v4_3_report.json"

REQUIRED_FILES = (
    "config.json",
    "norm.npz",
    *(f"member-{i}.pt" for i in range(5)),
)

DEMO_ALLOWLIST = (
    "parallelogram",
    "hooke_spring",
    "microscope",
    "titration",
    "dna",
    "organic",
    "redox",
    "precipitation",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package() -> dict[str, Any]:
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    cfg = json.loads((SRC_ROOT / "config.json").read_text(encoding="utf-8"))

    stage_root = DST_ROOT.parent / f".{DST_ROOT.name}.staging"
    backup_root = DST_ROOT.parent / f".{DST_ROOT.name}.backup"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    file_records: list[dict[str, Any]] = []
    all_ok = True
    for rel in REQUIRED_FILES:
        src = SRC_ROOT / rel
        if not src.is_file():
            shutil.rmtree(stage_root, ignore_errors=True)
            raise FileNotFoundError(f"Missing Universal v4 source file: {src}")
        dst = stage_root / rel
        shutil.copy2(src, dst)
        sh = sha256_file(src)
        dh = sha256_file(dst)
        ok = sh == dh
        all_ok = all_ok and ok
        file_records.append({
            "file": rel,
            "bytes": dst.stat().st_size,
            "sha256_source": sh,
            "sha256_copy": dh,
            "identical": ok,
        })

    if not all_ok or len(file_records) != 7:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise RuntimeError(f"Staging verification failed: all_ok={all_ok} files={len(file_records)}")

    c2 = rep["confirm_v2"]
    extra = rep["extra_blind"]
    manifest = {
        "model_id": "universal-v4.3-unified",
        "experiment_types": list(DEMO_ALLOWLIST),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env_var": "LAB_UNIVERSAL_V4_MODEL",
        "enable_value": "v4_2",
        "default_value": "off",
        "rollback_artifact": "output/universal-v4.2-20261128",
        "actions": list(cfg["actions"]),
        "dilations": list(cfg.get("dilations", [1, 2, 4, 8, 16])),
        "feature_layout": {
            "total_dim": 11521,
            "segments": ["rgb_window_4608", "dino_window_4608", "hand_window_2304", "hand_seen_1"],
        },
        "serving_config": {
            "action_model": "universal_v4",
            "temperature": 0.9,
            "temporal_decoder": "viterbi",
            "viterbi_stay_bonus": 2.0,
            "viterbi_order_penalty": 1.0,
        },
        "benchmarks": {
            "confirm_v2_6exp_macro_avg": {
                "window_acc": round(float(np.mean([c2[e]["universal_v4_3"]["window_acc"] for e in c2])), 6),
                "macro_f1": round(float(np.mean([c2[e]["universal_v4_3"]["macro_f1"] for e in c2])), 6),
                "grounded_step": round(float(np.mean([c2[e]["universal_v4_3"]["grounded_step"] for e in c2])), 6),
                "f1@0.25": round(float(np.mean([c2[e]["universal_v4_3"]["f1@0.25"] for e in c2])), 6),
                "f1@0.50": round(float(np.mean([c2[e]["universal_v4_3"]["f1@0.50"] for e in c2])), 6),
                "edit": round(float(np.mean([c2[e]["universal_v4_3"]["edit"] for e in c2])), 6),
            },
            "confirm_v2_by_experiment": {
                e: {k: round(float(c2[e]["universal_v4_3"][k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")}
                for e in c2
            },
            "extra_blind_by_experiment": {
                e: {k: round(float(extra[e][k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")}
                for e in ("organic", "redox", "precipitation")
            },
        },
        "total_files": len(file_records),
        "all_sha256_identical": all_ok,
        "files": file_records,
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


def verify_serving_parity() -> None:
    """Verify packaged universal_v4_serving output matches offline evaluator to <1e-5 on a real confirm_v2 video."""
    import experiment_evaluation as ev
    import predict_universal_video as served
    import run_confirm_v2 as confirm_v2
    import train_universal_v4 as trainer
    import universal_v4_serving as u4s

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec = confirm_v2.load_confirm_records()["parallelogram"][0]
    bvid = rec["bvid"]
    rgb = np.load(confirm_v2.FEAT_DIR / "rgb" / f"{bvid}.npy").astype(np.float32)
    with np.load(confirm_v2.FEAT_DIR / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
        g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
    times = served.window_times(len(rgb))
    proto = ev.build_protocol("parallelogram")
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})

    # Packaged serving path
    probs_srv, actions_srv = u4s.predict_universal_v4(rgb, g, h, p, times, allowed, DST_ROOT, device)

    # Offline trainer path
    models, actions_off, mean, std, _ = u4s.load_universal_v4(SRC_ROOT, device)
    probs_off = trainer.predict_v41_ensemble(models, rgb, g, h, p, times, "parallelogram", actions_off, mean, std, device)

    assert actions_srv == actions_off
    max_diff = float(np.max(np.abs(probs_srv - probs_off)))
    if max_diff > 1e-5:
        raise RuntimeError(f"Universal v4 serving parity FAILED: max_diff={max_diff}")
    print(f"[Parity] OK on {bvid} (parallelogram): max_abs_diff={max_diff:.2e}, windows={len(times)}", flush=True)


if __name__ == "__main__":
    m = package()
    print(f"[Package] Published {DST_ROOT} ({m['total_files']} files, sha256_ok={m['all_sha256_identical']})", flush=True)
    verify_serving_parity()
