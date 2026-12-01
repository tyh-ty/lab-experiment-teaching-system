"""Atomically package Unified Universal v5 (RGB+DINO+Hand+0.5Hz V-JEPA 2) into backend/models/universal-v5/
with SHA-256 manifest and 0-diff serving parity verification.
"""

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

SRC_ROOT = ROOT / "output/universal-v5.1-20261129"
DST_ROOT = ROOT / "backend/models/universal-v5"
REPORT_PATH = SRC_ROOT / "universal_v5_report.json"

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
    "enzyme",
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
            raise FileNotFoundError(f"Missing Universal v5 source file: {src}")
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
        "model_id": "universal-v5.1-vjepa2-unified",
        "experiment_types": list(DEMO_ALLOWLIST),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env_var": "LAB_UNIVERSAL_V5_MODEL",
        "enable_value": "v5_vjepa2",
        "default_value": "off",
        "rollback_artifact": "output/universal-v5-20261129",
        "actions": list(cfg["actions"]),
        "dilations": list(cfg.get("dilations", [1, 2, 4, 8, 16])),
        "feature_layout": {
            "total_dim": 13570,
            "segments": ["rgb_window_4608", "dino_window_4608", "hand_window_2304", "hand_seen_1", "vjepa2_0.5hz_2048", "has_vjepa_1"],
        },
        "serving_config": {
            "action_model": "universal_v5",
            "vjepa2_stride_frames": 10,
            "temperature": 0.9,
            "temporal_decoder": "viterbi",
            "viterbi_stay_bonus": 2.0,
            "viterbi_order_penalty": 1.0,
        },
        "benchmarks": {
            "confirm_v2_6exp_macro_avg": {
                "window_acc": round(float(np.mean([c2[e]["universal_v5"]["window_acc"] for e in c2])), 6),
                "macro_f1": round(float(np.mean([c2[e]["universal_v5"]["macro_f1"] for e in c2])), 6),
                "grounded_step": round(float(np.mean([c2[e]["universal_v5"]["grounded_step"] for e in c2])), 6),
                "f1@0.25": round(float(np.mean([c2[e]["universal_v5"]["f1@0.25"] for e in c2])), 6),
                "f1@0.50": round(float(np.mean([c2[e]["universal_v5"]["f1@0.50"] for e in c2])), 6),
                "edit": round(float(np.mean([c2[e]["universal_v5"]["edit"] for e in c2])), 6),
            },
            "confirm_v2_by_experiment": {
                e: {k: round(float(c2[e]["universal_v5"][k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")}
                for e in c2
            },
            "extra_blind_by_experiment": {
                e: {k: round(float(extra[e][k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")}
                for e in ("organic", "redox", "precipitation", "enzyme")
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
    import experiment_evaluation as ev
    import predict_universal_video as served
    import run_confirm_v2 as confirm_v2
    import train_universal_v5 as trainer
    import universal_v5_serving as u5s

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec = confirm_v2.load_confirm_records()["hooke_spring"][0]
    bvid = rec["bvid"]
    rgb = np.load(confirm_v2.FEAT_DIR / "rgb" / f"{bvid}.npy").astype(np.float32)
    with np.load(confirm_v2.FEAT_DIR / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
        g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
    with np.load(ROOT / "output/vjepa2-v5-20261129/features" / f"{bvid}.npz", allow_pickle=False) as z:
        vj_ends, vj_feats = z["ends"].astype(np.int32), z["features"].astype(np.float32)
    times = served.window_times(len(rgb))
    proto = ev.build_protocol("hooke_spring")
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})

    probs_srv, actions_srv = u5s.predict_universal_v5(rgb, g, h, p, vj_ends, vj_feats, times, allowed, DST_ROOT, device)
    models, actions_off, mean, std, _ = u5s.load_universal_v5(SRC_ROOT, device)
    probs_off = trainer.predict_v5_ensemble(models, bvid, rgb, g, h, p, times, "hooke_spring", actions_off, mean, std, device)

    assert actions_srv == actions_off
    max_diff = float(np.max(np.abs(probs_srv - probs_off)))
    if max_diff > 1e-5:
        raise RuntimeError(f"Universal v5 serving parity FAILED: max_diff={max_diff}")
    print(f"[Parity v5] OK on {bvid} (hooke_spring): max_abs_diff={max_diff:.2e}, windows={len(times)}", flush=True)


if __name__ == "__main__":
    m = package()
    print(f"[Package] Published {DST_ROOT} ({m['total_files']} files, sha256_ok={m['all_sha256_identical']})", flush=True)
    verify_serving_parity()
