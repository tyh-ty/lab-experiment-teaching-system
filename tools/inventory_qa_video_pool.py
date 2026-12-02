"""Read-only inventory of playable real videos & shadow logs across all 19 protocols.

Strictly read-only (zero GPU, zero DB writes). Maps each protocol in
`backend/models/actions/registry.json` to:
  - Playable local real video files (deduplicated by file stem / bvid) across `datasets/`
    and `output/independent-five-20261201/` (strictly excluding Blender sim directories).
  - Current shadow-scoring & committed internal QA audit counts from SQLite (if present).
  - Existing gold-set status & exact remaining video/audit gap to satisfy the 10-video
    internal QA gate (`verify_release_gate.py`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "backend/models/actions/registry.json"
DEFAULT_DB = ROOT / "backend/output/analysis-tasks.sqlite3"
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}

# Explicit mapping from dataset subdirectories to canonical protocol IDs (real videos only, no sim).
REAL_VIDEO_SOURCES: list[tuple[str, str, str]] = [
    ("datasets/confirm-v2-fresh-20261128/microscope/raw", "microscope", "confirm_v2_holdout"),
    ("datasets/confirm-v2-fresh-20261128/titration/raw", "titration", "confirm_v2_holdout"),
    ("datasets/confirm-v2-fresh-20261128/dna/raw", "dna", "confirm_v2_holdout"),
    ("datasets/confirm-v2-fresh-20261128/hooke_spring/raw", "hooke_spring", "confirm_v2_holdout"),
    ("datasets/confirm-v2-fresh-20261128/parallelogram/raw", "parallelogram", "confirm_v2_holdout"),
    ("datasets/confirm-v2-fresh-20261128/thermodynamics/raw", "thermodynamics", "confirm_v2_holdout"),
    ("datasets/blind-test-20261127-electricity", "electricity", "blind_holdout"),
    ("datasets/public-20261123-electricity", "electricity", "train_or_dev"),
    ("datasets/public-20261126-electricity", "electricity", "train_or_dev"),
    ("datasets/public-20261127-electricity-batch3/raw", "electricity", "train_or_dev"),
    ("datasets/public-20261127-electricity-batch3", "electricity", "train_or_dev"),
    ("datasets/public-20261127-electricity-batch4/raw", "electricity", "train_or_dev"),
    ("datasets/simple-pendulum", "mechanics", "auto_pendulum"),
    ("datasets/wave1-physics-force-20261127/parallelogram/raw", "parallelogram", "wave1"),
    ("datasets/wave1-physics-force-20261127/hooke_spring/raw", "hooke_spring", "wave1"),
    ("datasets/wave1-physics-force-batch2-20261127/parallelogram/raw", "parallelogram", "wave1"),
    ("datasets/wave1-physics-force-batch2-20261127/hooke_spring/raw", "hooke_spring", "wave1"),
    ("datasets/wave2-wetlab-20261127/titration/raw", "titration", "wave2"),
    ("datasets/wave2-wetlab-20261127/dna/raw", "dna", "wave2"),
    ("datasets/wave2-wetlab-20261127/enzyme/raw", "enzyme", "wave2"),
    ("datasets/wave2-wetlab-20261127/thermodynamics/raw", "thermodynamics", "wave2"),
    ("datasets/wave3-expand-20261127/microscope/raw", "microscope", "wave3"),
    ("datasets/wave3-expand-20261127/cell/raw", "cell", "wave3"),
    ("datasets/wave3-expand-20261127/organic/raw", "organic", "wave3"),
    ("datasets/wave3-expand-20261127/precipitation/raw", "precipitation", "wave3"),
    ("datasets/wave3-expand-20261127/redox/raw", "redox", "wave3"),
    ("datasets/wave3-expand-20261127/optics/raw", "optics", "wave3"),
    ("datasets/wave3-expand-20261127/hooke_spring/raw", "hooke_spring", "wave3"),
    ("datasets/wave4-wetlab-boost-20261129/titration/raw", "titration", "wave4"),
    ("datasets/wave4-wetlab-boost-20261129/dna/raw", "dna", "wave4"),
    ("datasets/wave4-wetlab-boost-20261129/thermodynamics/raw", "thermodynamics", "wave4"),
    ("datasets/wave5-force-microscope-20261130/parallelogram/raw", "parallelogram", "wave5"),
    ("datasets/wave5-force-microscope-20261130/hooke_spring/raw", "hooke_spring", "wave5"),
    ("datasets/wave5-force-microscope-20261130/microscope/raw", "microscope", "wave5"),
    ("datasets/wave6-optics-20261130/optics/raw", "optics", "wave6"),
    ("datasets/wave7-chembio-20261130/enzyme/raw", "enzyme", "wave7"),
    ("datasets/wave7-chembio-20261130/cell/raw", "cell", "wave7"),
    ("datasets/wave7-chembio-20261130/organic/raw", "organic", "wave7"),
    ("datasets/wave7-chembio-20261130/precipitation/raw", "precipitation", "wave7"),
    ("datasets/wave7-chembio-20261130/redox/raw", "redox", "wave7"),
    ("datasets/alum", "alum_preparation", "legacy_real"),
]


def _scan_dir_videos(directory: Path, bucket: str) -> list[tuple[Path, str, str]]:
    """Scan direct video files and 1-level real video subdirectories (skipping sim/b3d dirs)."""
    if not directory.is_dir():
        return []
    found: list[tuple[Path, str, str]] = []
    for p in sorted(directory.iterdir()):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.stat().st_size > 1024:
            found.append((p, p.stem, bucket))
        elif p.is_dir():
            name_low = p.name.lower()
            if name_low.startswith(("b3d-", "sim-", "contact_sheets", "frames_")):
                continue
            sub_bucket = bucket
            if bucket == "auto_pendulum":
                sub_bucket = (
                    "blind_holdout"
                    if ("independent" in name_low or "ood" in name_low or "validation" in name_low)
                    else "train_or_dev"
                )
            dir_key = p.name.split("-")[0] if p.name.startswith("BV") else p.name
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in VIDEO_EXTS and child.stat().st_size > 1024:
                    key = dir_key if p.name.startswith("BV") else child.stem
                    found.append((child, key, sub_bucket))
    return found


def _scan_independent_five() -> dict[str, dict[str, Path]]:
    out: dict[str, dict[str, Path]] = defaultdict(dict)
    ann_path = ROOT / "output/independent-five-20261201/blind_annotations.json"
    if not ann_path.is_file():
        return out
    ann = json.loads(ann_path.read_text(encoding="utf-8"))
    for key, val in ann.items():
        if not isinstance(val, dict) or not val.get("valid_real_lab", True):
            continue
        if "/" not in key:
            continue
        exp_id, vid = key.split("/", 1)
        mp4 = ROOT / "output/independent-five-20261201" / exp_id / vid / f"{vid}.mp4"
        if mp4.is_file():
            out[exp_id][vid] = mp4
    return out


def _read_sqlite_shadow_counts(db_path: Path) -> dict[str, dict[str, int]]:
    if not db_path.is_file():
        return {}
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        has_shadow = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_scoring_logs'"
        ).fetchone()
        if not has_shadow:
            return {}
        has_qa = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='shadow_qa_audits'"
        ).fetchone()
        qa_counts: dict[str, int] = {}
        if has_qa:
            for r in conn.execute(
                "SELECT protocol_id, COUNT(*) AS c FROM shadow_qa_audits GROUP BY protocol_id"
            ).fetchall():
                qa_counts[str(r["protocol_id"])] = int(r["c"] or 0)
        out: dict[str, dict[str, int]] = {}
        for r in conn.execute(
            """
            SELECT protocol_id,
                   COUNT(*) AS total,
                   SUM(CASE WHEN quality_attenuated = 1 THEN 1 ELSE 0 END) AS attenuated
            FROM shadow_scoring_logs
            GROUP BY protocol_id
            """
        ).fetchall():
            pid = str(r["protocol_id"])
            out[pid] = {
                "shadowTotal": int(r["total"] or 0),
                "shadowAttenuated": int(r["attenuated"] or 0),
                "committedQaAudits": qa_counts.get(pid, 0),
            }
        return out
    finally:
        conn.close()


def _load_wave_blind_ids() -> dict[str, set[str]]:
    """Load explicit blind/eval holdout video IDs from wave1/wave2/wave3 metadata."""
    ml_dir = ROOT / "ml"
    backend_dir = ROOT / "backend"
    for p in (ml_dir, backend_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    out: dict[str, set[str]] = defaultdict(set)
    try:
        import run_wave1_physics_force as w1

        for r in w1.load_wave1_records():
            if r.get("split") in ("blind", "eval") and r.get("bvid"):
                out[str(r["experiment"])].add(str(r["bvid"]))
    except Exception:
        pass
    try:
        import run_wave2_wetlab as w2

        for r in w2.load_wave2_records():
            if r.get("split") in ("blind", "eval") and r.get("bvid"):
                out[str(r["experiment"])].add(str(r["bvid"]))
    except Exception:
        pass
    try:
        import run_wave3_all as w3

        for exp_id, recs in w3.load_wave3_records().items():
            for r in recs:
                if r.get("split") in ("blind", "eval") and r.get("bvid"):
                    out[str(exp_id)].add(str(r["bvid"]))
    except Exception:
        pass
    return out


def _load_calibration_video_stems() -> dict[str, set[str]]:
    """Return video stems used during quality_proxies.py calibration for transparency."""
    cal_path = ROOT / "output/quality-proxy-calibration/report.json"
    out: dict[str, set[str]] = defaultdict(set)
    if not cal_path.is_file():
        return out
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    for exp_id in ("microscope", "titration"):
        for rec in (data.get(exp_id) or {}).get("records", []):
            vp = rec.get("video")
            if isinstance(vp, str) and vp:
                out[exp_id].add(Path(vp).stem)
    return out


def build_inventory(db_path: Path = DEFAULT_DB) -> dict[str, Any]:
    registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    wave_blind_ids = _load_wave_blind_ids()
    calibration_stems = _load_calibration_video_stems()
    by_exp_videos: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    trained_stems: dict[str, set[str]] = defaultdict(set)

    for rel_dir, exp_id, bucket in REAL_VIDEO_SOURCES:
        for vid_path, stem, resolved_bucket in _scan_dir_videos(ROOT / rel_dir, bucket):
            if stem in wave_blind_ids.get(exp_id, set()):
                resolved_bucket = f"{resolved_bucket}_blind"
            is_holdout = ("holdout" in resolved_bucket) or ("blind" in resolved_bucket)
            if not is_holdout:
                # Source-ID level leakage guard: if a video stem appears in any non-holdout/train bucket,
                # never promote it into holdoutVideos even if an `-ood` sibling folder also exists.
                trained_stems[exp_id].add(stem)
                if stem not in by_exp_videos[exp_id]:
                    by_exp_videos[exp_id][stem] = {
                        "path": str(vid_path.relative_to(ROOT)).replace("\\", "/"),
                        "bucket": resolved_bucket,
                    }
                else:
                    by_exp_videos[exp_id][stem]["bucket"] = resolved_bucket
            else:
                if stem in trained_stems[exp_id]:
                    continue
                if stem not in by_exp_videos[exp_id]:
                    by_exp_videos[exp_id][stem] = {
                        "path": str(vid_path.relative_to(ROOT)).replace("\\", "/"),
                        "bucket": resolved_bucket,
                    }
                else:
                    # Replace with the actual holdout path rather than keeping a non-holdout path.
                    by_exp_videos[exp_id][stem] = {
                        "path": str(vid_path.relative_to(ROOT)).replace("\\", "/"),
                        "bucket": resolved_bucket,
                    }

    for exp_id, vids in _scan_independent_five().items():
        for stem, vid_path in vids.items():
            if stem in trained_stems[exp_id]:
                continue
            if stem not in by_exp_videos[exp_id]:
                by_exp_videos[exp_id][stem] = {
                    "path": str(vid_path.relative_to(ROOT)).replace("\\", "/"),
                    "bucket": "independent_five_blind",
                }

    sqlite_counts = _read_sqlite_shadow_counts(db_path)
    rows: list[dict[str, Any]] = []

    tier_order = {"tier1_auto": 0, "tier1_candidate": 1, "tier2_assisted": 2}
    for exp_id, entry in sorted(
        registry.items(), key=lambda kv: (tier_order.get(kv[1].get("tier", ""), 9), kv[0])
    ):
        vids = by_exp_videos.get(exp_id, {})
        cal_set = calibration_stems.get(exp_id, set())
        holdout_items = [
            {
                "videoId": stem,
                "path": info["path"],
                "bucket": info["bucket"],
                "usedInQualityProxyCalibration": stem in cal_set,
            }
            for stem, info in sorted(vids.items())
            if ("holdout" in info["bucket"] or "blind" in info["bucket"])
            and stem not in trained_stems[exp_id]
        ]
        holdout_count = len(holdout_items)
        gold_rel = entry.get("gold_set_path")
        gold_exists = bool(gold_rel and (ROOT / gold_rel).is_file())
        sc = sqlite_counts.get(exp_id, {"shadowTotal": 0, "shadowAttenuated": 0, "committedQaAudits": 0})
        need_gold = 10 if gold_rel else 0
        gap_audits = max(0, need_gold - sc["committedQaAudits"])
        rows.append(
            {
                "experiment": exp_id,
                "name": entry.get("name"),
                "tier": entry.get("tier"),
                "activeModel": entry.get("active_model"),
                "playableUniqueRealVideos": len(vids),
                "holdoutOrBlindVideos": holdout_count,
                "holdoutVideos": holdout_items,
                "shadowTotal": sc["shadowTotal"],
                "shadowAttenuated": sc["shadowAttenuated"],
                "committedQaAudits": sc["committedQaAudits"],
                "goldSetRequired": bool(gold_rel),
                "goldSetPresent": gold_exists,
                "qaAuditsNeededForGate": gap_audits,
            }
        )

    return {
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dbPath": str(db_path),
        "totalProtocols": len(rows),
        "rows": rows,
    }


def render_markdown(inv: dict[str, Any]) -> str:
    lines = [
        "# 19-Experiment Real Video & Internal QA Readiness Inventory",
        "",
        f"- **Generated At**: `{inv['generatedAt']}`",
        f"- **Task DB**: `{inv['dbPath']}`",
        "",
        "| Experiment | Tier | Active Model | Unique Real Videos | Holdout/Blind | Shadow Logs | QA Audits | Gold Gate Gap |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in inv["rows"]:
        gap_str = f"{r['qaAuditsNeededForGate']} needed" if r["goldSetRequired"] else "N/A (Tier-2)"
        lines.append(
            f"| `{r['experiment']}` | `{r['tier']}` | `{r['activeModel']}` | "
            f"{r['playableUniqueRealVideos']} | {r['holdoutOrBlindVideos']} | "
            f"{r['shadowTotal']} | {r['committedQaAudits']} | {gap_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/qa-inventory")
    args = ap.parse_args()

    inv = build_inventory(args.db)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "inventory.json").write_text(
        json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = render_markdown(inv)
    (args.out_dir / "REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
