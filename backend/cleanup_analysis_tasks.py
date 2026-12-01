"""Safe retention cleanup for analysis task sidecars, inference caches, and uploaded videos.

Protects all files referenced by active (`pending` / `processing`) tasks and supports
age-based retention (`--max-age-days`), upload quota enforcement (`--max-upload-gb`),
and `--dry-run` inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = Path(__file__).resolve().parent / "output" / "analysis-tasks.sqlite3"
DEFAULT_UPLOAD_DIR = ROOT / "frontend" / "public" / "uploads"
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".avi", ".mkv"}


def _load_db_references(db_path: Path) -> tuple[set[str], set[Path], set[str]]:
    """Return (active_task_ids, active_video_paths, referenced_result_names)."""
    active_ids: set[str] = set()
    active_videos: set[Path] = set()
    referenced_results: set[str] = set()
    if not db_path.is_file():
        return active_ids, active_videos, referenced_results
    conn = sqlite3.connect(str(db_path), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT task_id, status, video_path, result_path FROM analysis_tasks"
        ).fetchall()
    except sqlite3.Error:
        return active_ids, active_videos, referenced_results
    finally:
        conn.close()

    for row in rows:
        if row["result_path"]:
            referenced_results.add(str(row["result_path"]))
        if row["status"] in {"pending", "processing"}:
            active_ids.add(str(row["task_id"]))
            if row["video_path"]:
                try:
                    active_videos.add(Path(row["video_path"]).resolve())
                except OSError:
                    pass
    return active_ids, active_videos, referenced_results


def cleanup_storage(
    *,
    db_path: Path = DEFAULT_DB,
    upload_dir: Path = DEFAULT_UPLOAD_DIR,
    max_age_days: float = 30.0,
    max_upload_gb: float = 20.0,
    dry_run: bool = False,
    now: float | None = None,
) -> dict[str, Any]:
    now_ts = time.time() if now is None else float(now)
    cutoff_ts = now_ts - max(0.0, max_age_days) * 86400.0
    max_upload_bytes = int(max(0.0, max_upload_gb) * (1024**3))

    active_ids, active_videos, referenced_results = _load_db_references(db_path)
    removed_orphan_results: list[str] = []
    removed_inference_dirs: list[str] = []
    removed_uploads: list[str] = []
    freed_bytes = 0

    # 1. Remove unreferenced sidecar result JSONs older than cutoff
    result_dir = db_path.parent / "task-results"
    if result_dir.is_dir():
        for p in sorted(result_dir.iterdir()):
            if not p.is_file():
                continue
            if p.name in referenced_results:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime < cutoff_ts:
                freed_bytes += st.st_size
                removed_orphan_results.append(str(p))
                if not dry_run:
                    p.unlink(missing_ok=True)

    # 2. Remove expired per-task inference scratch directories for non-active tasks
    infer_dir = db_path.parent / "experiment-inference"
    if infer_dir.is_dir():
        for child in sorted(infer_dir.iterdir()):
            if not child.is_dir() or child.name in active_ids:
                continue
            try:
                mtime = child.stat().st_mtime
            except OSError:
                continue
            if mtime < cutoff_ts:
                size = sum(f.stat().st_size for f in child.rglob("*") if f.is_file())
                freed_bytes += size
                removed_inference_dirs.append(str(child))
                if not dry_run:
                    shutil.rmtree(child, ignore_errors=True)

    # 3. Clean expired uploads and enforce upload quota (oldest first), never touching active task videos
    if upload_dir.is_dir():
        candidates: list[tuple[float, int, Path]] = []
        for p in sorted(upload_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            resolved = p.resolve()
            if resolved in active_videos:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime < cutoff_ts:
                freed_bytes += st.st_size
                removed_uploads.append(str(p))
                if not dry_run:
                    p.unlink(missing_ok=True)
            else:
                candidates.append((st.st_mtime, st.st_size, p))

        # Enforce total upload size cap on remaining non-active videos (oldest first)
        total_remaining = sum(sz for _, sz, _ in candidates)
        if max_upload_bytes > 0 and total_remaining > max_upload_bytes:
            candidates.sort(key=lambda item: item[0])
            for _, sz, p in candidates:
                if total_remaining <= max_upload_bytes:
                    break
                total_remaining -= sz
                freed_bytes += sz
                removed_uploads.append(str(p))
                if not dry_run:
                    p.unlink(missing_ok=True)

    return {
        "dryRun": dry_run,
        "maxAgeDays": max_age_days,
        "maxUploadGb": max_upload_gb,
        "protectedActiveTasks": len(active_ids),
        "removedOrphanResults": removed_orphan_results,
        "removedInferenceDirs": removed_inference_dirs,
        "removedUploads": removed_uploads,
        "freedBytes": freed_bytes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean expired analysis task artifacts and uploads.")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Path to analysis-tasks.sqlite3")
    parser.add_argument("--upload-dir", default=str(DEFAULT_UPLOAD_DIR), help="Path to uploads directory")
    parser.add_argument("--max-age-days", type=float, default=30.0, help="Retention window in days")
    parser.add_argument("--max-upload-gb", type=float, default=20.0, help="Upload directory quota in GB")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be deleted without modifying disk")
    args = parser.parse_args(argv)

    summary = cleanup_storage(
        db_path=Path(args.db),
        upload_dir=Path(args.upload_dir),
        max_age_days=args.max_age_days,
        max_upload_gb=args.max_upload_gb,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
