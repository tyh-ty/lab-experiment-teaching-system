"""Atomically upgrade physics-force-specialist to Wave 3C and publish microscope-specialist with SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
W3_ROOT = ROOT / "output/wave3-expand-20261127"
W3_REPORT = W3_ROOT / "wave3_report.json"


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
        sh = sha256_file(src_file)
        dh = sha256_file(dst_file)
        records.append({
            "file": rel.as_posix(),
            "bytes": dst_file.stat().st_size,
            "sha256_source": sh,
            "sha256_copy": dh,
            "identical": sh == dh,
        })
    return records


def atomic_publish(src_heads_dir: Path, dst_root: Path, manifest_base: dict[str, Any]) -> dict[str, Any]:
    stage_root = dst_root.parent / f".{dst_root.name}.staging"
    backup_root = dst_root.parent / f".{dst_root.name}.backup"
    if stage_root.exists():
        shutil.rmtree(stage_root)
    stage_root.mkdir(parents=True, exist_ok=True)

    contents: dict[str, Any] = {}
    all_ok = True
    total_files = 0
    for name in ("universal-v3", "dino-candidate"):
        src_dir = src_heads_dir / name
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
        raise RuntimeError(f"Staging verification failed for {dst_root.name}: all_ok={all_ok} total_files={total_files}")

    manifest = {
        **manifest_base,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_files": total_files,
        "all_sha256_identical": all_ok,
        "contents": contents,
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
    return manifest


def _pick(row: dict[str, Any]) -> dict[str, float]:
    keys = ("window_acc", "macro_f1", "grounded_step", "f1@0.25", "f1@0.50", "edit")
    out = {k: round(float(row[k]), 6) for k in keys}
    if out["window_acc"] <= 0.0 or out["f1@0.25"] <= 0.0 or out["f1@0.50"] <= 0.0:
        raise ValueError(f"Unexpected non-positive benchmark metrics: {out}")
    return out


def main() -> None:
    rep = json.loads(W3_REPORT.read_text(encoding="utf-8"))

    # 1. Upgrade physics-force-specialist to Wave 3C (retaining output/wave1-physics-force-20261127/heads/ for rollback)
    pf = rep["wave3c_physics_force_v2"]
    pf_manifest = atomic_publish(
        W3_ROOT / "physics_force_v2_heads",
        ROOT / "backend/models/physics-force-specialist",
        {
            "model_id": "physics-force-wave3c-heads",
            "experiment_types": ["parallelogram", "hooke_spring"],
            "env_var": "LAB_PHYSICS_FORCE_MODEL",
            "enable_value": "wave3c_heads",
            "compatible_aliases": ["wave1_heads", "specialist", "on", "1", "true"],
            "default_value": "universal",
            "rollback_artifact": "output/wave1-physics-force-20261127/heads",
            "serving_config": {
                "action_model": "v3_dino_blend",
                "blend_weight": 0.58,
                "blend_temperature": 0.9,
                "redox_bg_adaptive": False,
                "temporal_decoder": "viterbi",
                "viterbi_stay_bonus": 2.0,
                "viterbi_order_penalty": 1.0,
            },
            "benchmarks": {
                "hooke_spring_3videos": {
                    "wave1_threshold": _pick(pf["hooke_spring"]["wave1_thr"]),
                    "wave3c_viterbi_o1": _pick(pf["hooke_spring"]["wave3c_vit"]),
                    "hang_weight_f1_wave1": round(float(pf["hooke_spring"]["wave1_thr"]["per_class_f1"]["hang_weight"]), 6),
                    "hang_weight_f1_wave3c": round(float(pf["hooke_spring"]["wave3c_vit"]["per_class_f1"]["hang_weight"]), 6),
                },
                "parallelogram_3videos": {
                    "wave1_viterbi_o1": _pick(pf["parallelogram"]["wave1_vit"]),
                    "wave3c_viterbi_o1": _pick(pf["parallelogram"]["wave3c_vit"]),
                    "pull_scale_f1_wave1": round(float(pf["parallelogram"]["wave1_vit"]["per_class_f1"]["pull_scale"]), 6),
                    "pull_scale_f1_wave3c": round(float(pf["parallelogram"]["wave3c_vit"]["per_class_f1"]["pull_scale"]), 6),
                    "tradeoff_note": "F1@0.25 -2.08pp and F1@0.50 -1.33pp vs Wave 1, while GrdStp holds at 100%, WinAcc +0.49pp, Edit +1.32pp, pull_scale +0.25pp.",
                },
            },
        },
    )
    print(f"[Package] Upgraded physics-force-specialist -> {pf_manifest['model_id']} ({pf_manifest['total_files']} files, sha256_ok={pf_manifest['all_sha256_identical']})", flush=True)

    # 2. Publish microscope-specialist (Wave 3A)
    mic = rep["wave3a_micro_cell_optics"]
    mic_manifest = atomic_publish(
        W3_ROOT / "microscope_heads",
        ROOT / "backend/models/microscope-specialist",
        {
            "model_id": "microscope-wave3-heads",
            "experiment_types": ["microscope"],
            "env_var": "LAB_MICROSCOPE_MODEL",
            "enable_value": "wave3_heads",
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
            "benchmarks": {
                "microscope_blind_2videos": {
                    "before_universal": _pick(mic["microscope_blind2_before_universal"]),
                    "after_viterbi_o1": _pick(mic["microscope_blind2_after_vit"]),
                },
                "microscope_all7_universal_baseline": _pick(mic["microscope_all7_universal"]),
            },
        },
    )
    print(f"[Package] Published microscope-specialist -> {mic_manifest['model_id']} ({mic_manifest['total_files']} files, sha256_ok={mic_manifest['all_sha256_identical']})", flush=True)


if __name__ == "__main__":
    main()
