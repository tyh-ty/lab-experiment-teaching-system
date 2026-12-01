"""Package the Real33+Sim400 electricity specialist into backend/models/ with SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "output/electricity-real33-b3d400-strat65"
DST_ROOT = ROOT / "backend/models/electricity-real33-b3d400-joint"

SUBDIRS = (
    ("universal-v3", SRC_ROOT / "heads/universal-v3"),
    ("dino-candidate", SRC_ROOT / "heads/dino-candidate"),
    ("mstcn2-dino-hand-rgb", SRC_ROOT / "mstcn2_5seed"),
)

REPORT_BLIND_V1 = SRC_ROOT / "real24_vs_real33_report.json"
REPORT_BLIND_V2 = SRC_ROOT / "blind_v2_acceptance_report.json"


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


def _compact_metrics(row: dict[str, Any], *, require_grounded: bool = False) -> dict[str, Any]:
    required = ("window_acc", "macro_f1", "f1@0.25", "f1@0.50", "edit_score", "adjust_instrument", "wire_connect")
    for key in required:
        if key not in row:
            raise ValueError(f"Missing required benchmark field: {key}")
    if require_grounded and "grounded_step" not in row:
        raise ValueError("Missing required benchmark field: grounded_step")
    out = {
        "window_acc": round(float(row["window_acc"]), 6),
        "macro_f1": round(float(row["macro_f1"]), 6),
        "f1@0.25": round(float(row["f1@0.25"]), 6),
        "f1@0.50": round(float(row["f1@0.50"]), 6),
        "edit_score": round(float(row["edit_score"]), 6),
        "adjust_f1": round(float(row["adjust_instrument"]["f1"]), 6),
        "adjust_precision": round(float(row["adjust_instrument"]["precision"]), 6),
        "adjust_recall": round(float(row["adjust_instrument"]["recall"]), 6),
        "wire_f1": round(float(row["wire_connect"]["f1"]), 6),
        "adjust_to_wire": int(row["adjust_to_wire"]),
        "wire_to_adjust": int(row["wire_to_adjust"]),
    }
    if "grounded_step" in row:
        out["grounded_step"] = round(float(row["grounded_step"]), 6)
    if out["window_acc"] <= 0.0 or out["adjust_f1"] <= 0.0 or out["wire_f1"] <= 0.0:
        raise ValueError(f"Unexpected non-positive benchmark metrics: {out}")
    return out


def load_benchmarks() -> dict[str, Any]:
    if not REPORT_BLIND_V1.is_file():
        raise FileNotFoundError(f"Missing benchmark report: {REPORT_BLIND_V1}")
    if not REPORT_BLIND_V2.is_file():
        raise FileNotFoundError(f"Missing benchmark report: {REPORT_BLIND_V2}")

    r1 = json.loads(REPORT_BLIND_V1.read_text(encoding="utf-8"))
    r2 = json.loads(REPORT_BLIND_V2.read_text(encoding="utf-8"))

    dev_metrics = r1["dev_all5"]["metrics"]
    bv1_results = r1["blind_v1"]["results"]
    bv2_results = r2["results"]

    return {
        "dev_all5": _compact_metrics(dev_metrics["real33_joint_w20"]["dev_all5"]),
        "suite_b": _compact_metrics(dev_metrics["real33_joint_w20"]["suite_b"]),
        "blind_v1_5videos": _compact_metrics(bv1_results["real33_joint_w20"]["overall"], require_grounded=True),
        "blind_v1_vs_real24": _compact_metrics(bv1_results["real24_joint_w20"]["overall"], require_grounded=True),
        "blind_v2_3videos": _compact_metrics(bv2_results["real33_joint_w20"]["overall"], require_grounded=True),
        "blind_v2_vs_real24": _compact_metrics(bv2_results["real24_joint_w20"]["overall"], require_grounded=True),
        "blind_v2_notes": (
            "On 3-video Blind v2, real33_joint_w20 improved WinAcc (+2.25pp), Macro-F1 (+1.89pp), "
            "WireF1 (+2.21pp), AdjF1 (+0.18pp), and cut false-adjust duration per wiring minute by 55% "
            "(4.18 -> 1.87 s/min; 0.00 s/min on wiring-heavy BV1FK421Y7V3), while pooled F1@0.50 was "
            "-2.78pp vs real24_joint_w20 (55.56% vs 58.33%, 1 segment boundary difference on BV1mb421q7hE)."
        ),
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

    if not all_ok or total_files != 43:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise RuntimeError(f"Staging verification failed: all_ok={all_ok} total_files={total_files}")

    manifest = {
        "model_id": "electricity-real33-b3d400-joint",
        "experiment_type": "electricity",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env_switch": "LAB_ELECTRICITY_MODEL",
        "default_mode": "universal",
        "enable_values": ["real33_joint_w20", "specialist", "on", "1"],
        "rollback_values": ["universal", "off", "0"],
        "training_recipe": {
            "real_electricity_train_videos": 33,
            "frozen_non_electricity_videos": 74,
            "blender_sim_electricity_videos": 400,
            "stratified_real_ratio": 0.65,
            "sim_weight": 0.35,
            "real_only_stats": True,
            "head_steps": 9690,
            "mstcn2_steps": 1200,
            "seeds": [20261102, 20261103, 20261104, 20261105, 20261106],
            "feature_set": "dino_hand_rgb",
        },
        "serving_params": {
            "action_model": "v3_dino_mstcn2",
            "blend_weight": 0.58,
            "head_weights_rgb_dino_dinohand": [0.42, 0.29, 0.29],
            "blend_temperature": 0.9,
            "redox_bg_adaptive": False,
            "mstcn2_blend_weight": 0.20,
            "delta_adjust": 0.0,
            "temporal_decoder": "viterbi",
            "viterbi": {
                "stay_bonus": 2.0,
                "order_penalty": 1.0,
                "background_bias": 0.5,
                "minimum_confidence": 0.35,
                "min_segment_seconds": 1.0,
            },
        },
        "verification": {
            "all_files_identical": all_ok,
            "total_files": total_files,
            "members_per_arm": 5,
        },
        "benchmarks": benchmarks,
        "contents": contents,
    }

    deploy_path = stage_root / "DEPLOYMENT.json"
    deploy_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Atomic staged swap into DST_ROOT
    if backup_root.exists():
        shutil.rmtree(backup_root)
    if DST_ROOT.exists():
        DST_ROOT.rename(backup_root)
    try:
        stage_root.rename(DST_ROOT)
    except Exception:
        if backup_root.exists() and not DST_ROOT.exists():
            backup_root.rename(DST_ROOT)
        raise
    finally:
        if backup_root.exists():
            shutil.rmtree(backup_root, ignore_errors=True)
    return manifest


if __name__ == "__main__":
    m = package()
    v = m["verification"]
    print(f"Packaged {m['model_id']} -> {DST_ROOT}")
    print(f"total_files={v['total_files']} all_files_identical={v['all_files_identical']}")
    if not v["all_files_identical"]:
        raise SystemExit(1)
