"""Atomically package Wave 6 & Wave 7 4-branch V-JEPA 2 specialists:
  - backend/models/optics-v5-wave6/ (optics)
  - backend/models/chem-v5-wave7/   (redox, organic, precipitation)
  - backend/models/bio-v5-wave7/    (enzyme, cell)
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

import experiment_evaluation as ev
import predict_universal_video as served
import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v5 as v5
import universal_v5_serving as u5s

SRC_BASE = ROOT / "output/wave6-7-v5-specialists-20261130"
REPORT_PATH = SRC_BASE / "wave6_7_v5_report.json"

REQUIRED_FILES = (
    "config.json",
    "norm.npz",
    *(f"member-{i}.pt" for i in range(5)),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_one(
    *,
    src_root: Path,
    dst_root: Path,
    model_id: str,
    env_var: str,
    enable_value: str,
    experiments: tuple[str, ...],
    rep_section: dict[str, Any],
    mode_key: str,
    parity_exp: str,
    parity_rec: dict[str, Any],
    parity_feat_dir: Path,
) -> dict[str, Any]:
    cfg = {
        "actions": list(semantic.ACTIONS),
        "arch": "universal_v5_vjepa2",
        "dilations": list(v5.DILATIONS),
        "seeds": list(v5.SEEDS),
        "experiments": list(experiments),
        "mode": mode_key,
    }
    (src_root / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    stage_root = dst_root.parent / f".{dst_root.name}.staging"
    backup_root = dst_root.parent / f".{dst_root.name}.backup"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    file_records: list[dict[str, Any]] = []
    all_ok = True
    for rel in REQUIRED_FILES:
        src = src_root / rel
        if not src.is_file():
            shutil.rmtree(stage_root, ignore_errors=True)
            raise FileNotFoundError(f"Missing Wave 6/7 source file: {src}")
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
        raise RuntimeError(f"Staging verification failed for {model_id}")

    bl = rep_section["blind"]
    manifest = {
        "model_id": model_id,
        "experiment_types": list(experiments),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env_var": env_var,
        "enable_value": enable_value,
        "default_value": "universal",
        "rollback_artifact": "backend/models/universal-v5",
        "actions": list(cfg["actions"]),
        "dilations": list(cfg["dilations"]),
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
            "blind_by_experiment": {
                e: {k: round(float(bl[e][mode_key][k]), 6) for k in ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")}
                for e in experiments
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
        if dst_root.exists():
            dst_root.rename(backup_root)
        stage_root.rename(dst_root)
    except Exception:
        if not dst_root.exists() and backup_root.exists():
            backup_root.rename(dst_root)
        shutil.rmtree(stage_root, ignore_errors=True)
        raise
    else:
        if backup_root.exists():
            shutil.rmtree(backup_root, ignore_errors=True)

    # 0-diff serving parity check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bvid = parity_rec["bvid"]
    rgb = np.load(parity_feat_dir / "rgb" / f"{bvid}.npy").astype(np.float32)
    with np.load(parity_feat_dir / "dino" / f"{bvid}.npz", allow_pickle=False) as d:
        g, h, p = d["global"].astype(np.float32), d["hand"].astype(np.float32), d["present"].astype(bool)
    with np.load(ROOT / "output/vjepa2-v5-20261129/features" / f"{bvid}.npz", allow_pickle=False) as z:
        vj_ends, vj_feats = z["ends"].astype(np.int32), z["features"].astype(np.float32)
    times = served.window_times(len(rgb))
    proto = ev.build_protocol(parity_exp)
    allowed = sorted({l for s in proto["steps"] for l in s["acceptedLabels"]})

    probs_srv, actions_srv = u5s.predict_universal_v5(rgb, g, h, p, vj_ends, vj_feats, times, allowed, dst_root, device)
    models, actions_off, mean, std, _ = u5s.load_universal_v5(src_root, device)
    probs_off = v5.predict_v5_ensemble(models, bvid, rgb, g, h, p, times, parity_exp, actions_off, mean, std, device)
    assert actions_srv == actions_off
    max_diff = float(np.max(np.abs(probs_srv - probs_off)))
    if max_diff > 1e-5:
        raise RuntimeError(f"Serving parity FAILED for {model_id}: max_diff={max_diff}")
    print(f"[Packaged + Parity] {dst_root.name} ({model_id}) | files=7 sha256_ok=True | {bvid} max_abs_diff={max_diff:.2e}", flush=True)
    return manifest


def main() -> None:
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    w3_by = w3.load_wave3_records()
    w2_recs = w2.load_wave2_records()

    package_one(
        src_root=SRC_BASE / "optics_v5" / "mode_a_warm_ft",
        dst_root=ROOT / "backend/models/optics-v5-wave6",
        model_id="optics-v5-wave6-vjepa2",
        env_var="LAB_OPTICS_MODEL",
        enable_value="wave6_v5",
        experiments=("optics",),
        rep_section=rep["optics"],
        mode_key="mode_a_warm_ft",
        parity_exp="optics",
        parity_rec=w3_by["optics"][0],
        parity_feat_dir=w3.FEAT_DIR,
    )
    package_one(
        src_root=SRC_BASE / "chem_v5" / "mode_a_warm_ft",
        dst_root=ROOT / "backend/models/chem-v5-wave7",
        model_id="chem-v5-wave7-vjepa2",
        env_var="LAB_CHEM_MODEL",
        enable_value="wave7_v5",
        experiments=("redox", "organic", "precipitation"),
        rep_section=rep["chem"],
        mode_key="mode_a_warm_ft",
        parity_exp="organic",
        parity_rec=[r for r in w3_by["organic"] if r["split"] == "blind"][0],
        parity_feat_dir=w3.FEAT_DIR,
    )
    package_one(
        src_root=SRC_BASE / "bio_v5" / "mode_a_warm_ft",
        dst_root=ROOT / "backend/models/bio-v5-wave7",
        model_id="bio-v5-wave7-vjepa2",
        env_var="LAB_BIO_MODEL",
        enable_value="wave7_v5",
        experiments=("enzyme", "cell"),
        rep_section=rep["bio"],
        mode_key="mode_a_warm_ft",
        parity_exp="enzyme",
        parity_rec=[r for r in w2_recs if r["experiment"] == "enzyme" and r["split"] == "blind"][0],
        parity_feat_dir=w2.FEAT_DIR,
    )


if __name__ == "__main__":
    main()
