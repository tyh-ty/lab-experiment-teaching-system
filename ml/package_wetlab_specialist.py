"""Package the Wave 2 wet-lab specialist (dna, thermodynamics, titration) into backend/models/ with SHA-256 manifest."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "output/wave2-wetlab-20261127"
DST_ROOT = ROOT / "backend/models/wetlab-specialist"
REPORT_PATH = SRC_ROOT / "wave2_report.json"

APPROVED_EXPERIMENTS = ("dna", "thermodynamics", "titration")
EXCLUDED_EXPERIMENTS = ("redox", "precipitation", "enzyme")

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
        raise FileNotFoundError(f"Missing Wave 2 benchmark report: {REPORT_PATH}")
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    by_exp = rep["by_experiment"]
    metrics_keys = ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")
    out: dict[str, Any] = {}
    for exp_id in APPROVED_EXPERIMENTS:
        before = by_exp[exp_id]["before_deployed_universal"]
        after = by_exp[exp_id]["after_wave2_heads_viterbi"]
        if float(after["window_acc"]) <= 0.0 or float(after["f1@0.25"]) <= 0.0 or float(after["f1@0.50"]) <= 0.0:
            raise ValueError(f"Unexpected non-positive benchmark metrics for {exp_id}: {after}")
        out[f"{exp_id}_blind_2videos"] = {
            "before_universal": {k: round(float(before[k]), 6) for k in metrics_keys},
            "after_viterbi_o1": {k: round(float(after[k]), 6) for k in metrics_keys},
        }
    out["excluded_experiments"] = {
        "redox": "F1@0.50 remained 0.00% and grounded_step unchanged; kept on universal pending boundary refinement",
        "precipitation": "F1@0.25 and Edit regressed under Viterbi; kept on universal",
        "enzyme": "Deployed universal MS-TCN++ outperformed Wave 2 heads on F1@0.50 and Edit; kept on universal",
    }
    return out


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
        "model_id": "wetlab-wave2-heads",
        "experiment_types": list(APPROVED_EXPERIMENTS),
        "excluded_experiments": list(EXCLUDED_EXPERIMENTS),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "env_var": "LAB_WETLAB_MODEL",
        "enable_value": "wave2_heads",
        "default_value": "universal",
        "serving_config": {
            "action_model": "v3_dino_blend",
            "blend_weight": 0.58,
            "blend_temperature": 0.9,
            "redox_bg_adaptive": False,
            "temporal_decoder": "viterbi",
            "viterbi_stay_bonus": 2.0,
            "viterbi_order_penalty": 1.0,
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


if __name__ == "__main__":
    m = package()
    print(f"[Package] Published {DST_ROOT} ({m['total_files']} files, sha256_ok={m['all_sha256_identical']})", flush=True)
