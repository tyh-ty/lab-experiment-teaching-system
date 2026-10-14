"""Build a leakage-safe review queue from local simple-pendulum videos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS_ROOT = REPO_ROOT / "datasets" / "simple-pendulum"
DEFAULT_BENCHMARK = REPO_ROOT / "ml" / "benchmarks" / "simple-pendulum-v1.json"
DEFAULT_TRAINING_MANIFEST = (
    REPO_ROOT / "ml" / "benchmarks" / "simple-pendulum-model1-training-v1.json"
)
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "output" / "action-data" / "simple-pendulum-development-v1"
)
SOURCE_ID_PATTERN = re.compile(r"(BV[0-9A-Za-z]+)")
WEAK_ACTIONS = (
    "观察并累计计时",
    "静止/准备",
    "测量摆球直径",
    "释放并开始计时",
)


@dataclass(frozen=True)
class Candidate:
    source_id: str
    title: str
    uploader: str
    duration_s: float
    candidate_root: str
    candidate_directory: str
    preview_video: str
    source_video: str
    source_video_sha256: str
    duplicate_directories: list[str]
    review_focus: list[str]
    priority_score: float
    status: str
    exclusion_reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--training-manifest", type=Path, default=DEFAULT_TRAINING_MANIFEST
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--contact-sheet-limit", type=int, default=12)
    parser.add_argument("--contact-sheet-interval", type=float, default=15.0)
    parser.add_argument("--skip-contact-sheets", action="store_true")
    parser.add_argument("--force-contact-sheets", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def source_id_from_text(value: str) -> str | None:
    match = SOURCE_ID_PATTERN.search(value)
    return match.group(1) if match else None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_source_roles(manifest: dict[str, Any]) -> dict[str, set[str]]:
    roles: dict[str, set[str]] = {}
    for item in manifest.get("builtInDatasets", []):
        source_id = source_id_from_text(str(item.get("directory", "")))
        if source_id:
            roles.setdefault(source_id, set()).add("train")
    for item in manifest.get("extraDatasets", []):
        source_id = source_id_from_text(str(item.get("directory", "")))
        if source_id:
            role = str(item.get("role", "train"))
            roles.setdefault(source_id, set()).add(role)
    return roles


def benchmark_source_ids(manifest: dict[str, Any]) -> set[str]:
    return {
        str(item["sourceId"])
        for item in manifest.get("datasets", [])
        if isinstance(item, dict) and item.get("sourceId")
    }


def annotated_source_ids(datasets_root: Path) -> set[str]:
    source_ids: set[str] = set()
    for segments_path in datasets_root.glob("*/action_segments.csv"):
        source_id = source_id_from_text(segments_path.parent.name)
        if source_id:
            source_ids.add(source_id)
    return source_ids


def choose_video(directory: Path, *, preview_only: bool) -> Path | None:
    videos = [
        path
        for path in directory.glob("*.mp4")
        if "operation_" not in path.name and "skeleton" not in path.name
    ]
    if preview_only:
        previews = [path for path in videos if "preview" in path.stem]
        return max(previews, key=lambda path: path.stat().st_size, default=None)

    def rank(path: Path) -> tuple[int, int]:
        name = path.name.lower()
        if "1080" in name:
            quality = 4
        elif "720" in name:
            quality = 3
        elif "source_" in name and "preview" not in name:
            quality = 2
        else:
            quality = 1
        return quality, path.stat().st_size

    return max(videos, key=rank, default=None)


def candidate_round_score(root_name: str) -> int:
    match = re.search(r"round(\d+)", root_name)
    return int(match.group(1)) if match else 0


def review_focus(title: str, description: str) -> list[str]:
    text = f"{title} {description}"
    focus: list[str] = []
    keyword_groups = (
        ("测量摆球直径", ("直径", "游标", "卡尺", "摆球")),
        ("释放并开始计时", ("释放", "放开", "计时", "秒表", "周期")),
        ("观察并累计计时", ("计时", "秒表", "周期", "摆动", "数据")),
        ("静止/准备", ("准备", "调节", "安装", "实验操作", "单摆实验")),
    )
    for action, keywords in keyword_groups:
        if any(keyword in text for keyword in keywords):
            focus.append(action)
    focus.extend(action for action in WEAK_ACTIONS if action not in focus)
    return focus


def priority_score(
    root_name: str, duration_s: float, title: str, focus: list[str]
) -> float:
    score = candidate_round_score(root_name) * 10.0
    score += min(max(duration_s, 0.0), 600.0) / 60.0
    score += max(0.0, 8.0 - focus.index("测量摆球直径") * 2.0)
    if any(keyword in title for keyword in ("操作", "居家", "实验", "测量")):
        score += 8.0
    if duration_s > 900:
        score -= 8.0
    return round(score, 2)


def raw_candidates(datasets_root: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for candidate_root in sorted(datasets_root.glob("public-candidates*")):
        if not candidate_root.is_dir():
            continue
        for info_path in sorted(candidate_root.glob("*/source_preview.info.json")):
            metadata = load_json(info_path)
            source_id = str(metadata.get("id") or metadata.get("display_id") or "")
            source_id = source_id_from_text(source_id) or info_path.parent.name
            preview_video = choose_video(info_path.parent, preview_only=True)
            source_video = choose_video(info_path.parent, preview_only=False)
            if preview_video is None or source_video is None:
                continue
            grouped.setdefault(source_id, []).append(
                {
                    "source_id": source_id,
                    "title": str(metadata.get("title") or ""),
                    "uploader": str(metadata.get("uploader") or ""),
                    "description": str(metadata.get("description") or ""),
                    "duration_s": float(metadata.get("duration") or 0.0),
                    "candidate_root": candidate_root,
                    "candidate_directory": info_path.parent,
                    "preview_video": preview_video,
                    "source_video": source_video,
                }
            )
    return grouped


def select_candidates(
    datasets_root: Path,
    benchmark: dict[str, Any],
    training_manifest: dict[str, Any],
) -> list[Candidate]:
    frozen_sources = benchmark_source_ids(benchmark)
    source_roles = training_source_roles(training_manifest)
    annotated_sources = annotated_source_ids(datasets_root)
    candidates: list[Candidate] = []

    for source_id, entries in raw_candidates(datasets_root).items():
        selected = max(
            entries,
            key=lambda item: (
                candidate_round_score(item["candidate_root"].name),
                item["source_video"].stat().st_size,
            ),
        )
        if source_id in frozen_sources:
            status = "excluded"
            reason = "frozen-benchmark-source"
        elif source_id in source_roles:
            status = "excluded"
            reason = "registered-" + "+".join(sorted(source_roles[source_id]))
        elif source_id in annotated_sources:
            status = "excluded"
            reason = "already-annotated"
        else:
            status = "review"
            reason = ""

        focus = review_focus(selected["title"], selected["description"])
        candidates.append(
            Candidate(
                source_id=source_id,
                title=selected["title"],
                uploader=selected["uploader"],
                duration_s=round(selected["duration_s"], 3),
                candidate_root=repo_relative(selected["candidate_root"]),
                candidate_directory=repo_relative(selected["candidate_directory"]),
                preview_video=repo_relative(selected["preview_video"]),
                source_video=repo_relative(selected["source_video"]),
                source_video_sha256=file_sha256(selected["source_video"]),
                duplicate_directories=sorted(
                    repo_relative(item["candidate_directory"])
                    for item in entries
                    if item["candidate_directory"] != selected["candidate_directory"]
                ),
                review_focus=focus,
                priority_score=priority_score(
                    selected["candidate_root"].name,
                    selected["duration_s"],
                    selected["title"],
                    focus,
                ),
                status=status,
                exclusion_reason=reason,
            )
        )
    return sorted(
        candidates,
        key=lambda item: (item.status != "review", -item.priority_score, item.source_id),
    )


def write_csv(path: Path, candidates: list[Candidate]) -> None:
    fieldnames = (
        "source_id",
        "status",
        "priority_score",
        "title",
        "uploader",
        "duration_s",
        "review_focus",
        "preview_video",
        "source_video",
        "source_video_sha256",
        "exclusion_reason",
        "candidate_directory",
        "duplicate_directories",
    )
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for candidate in candidates:
            row = asdict(candidate)
            row["review_focus"] = " | ".join(candidate.review_focus)
            row["duplicate_directories"] = " | ".join(
                candidate.duplicate_directories
            )
            writer.writerow({field: row[field] for field in fieldnames})


def create_contact_sheets(
    output_dir: Path,
    candidates: list[Candidate],
    limit: int,
    interval: float,
    force: bool,
) -> list[str]:
    if limit <= 0:
        return []
    contact_sheet_script = REPO_ROOT / "ml" / "make_video_contact_sheet.py"
    contact_sheet_dir = output_dir / "contact-sheets"
    contact_sheet_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    review_candidates = [item for item in candidates if item.status == "review"][:limit]
    for candidate in review_candidates:
        output_path = contact_sheet_dir / f"{candidate.source_id}.jpg"
        if force or not output_path.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(contact_sheet_script),
                    str(REPO_ROOT / candidate.preview_video),
                    "--output",
                    str(output_path),
                    "--interval",
                    str(interval),
                ],
                check=True,
            )
        generated.append(repo_relative(output_path))
    return generated


def main() -> None:
    args = parse_args()
    if args.contact_sheet_limit < 0 or args.contact_sheet_interval <= 0:
        raise ValueError("Contact sheet limit must be non-negative and interval positive")
    benchmark = load_json(args.benchmark)
    training_manifest = load_json(args.training_manifest)
    candidates = select_candidates(args.datasets_root, benchmark, training_manifest)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    contact_sheets = []
    if not args.skip_contact_sheets:
        contact_sheets = create_contact_sheets(
            args.output_dir,
            candidates,
            args.contact_sheet_limit,
            args.contact_sheet_interval,
            args.force_contact_sheets,
        )

    review_count = sum(item.status == "review" for item in candidates)
    excluded_count = len(candidates) - review_count
    report = {
        "schemaVersion": 1,
        "queueId": "simple-pendulum-development-v1",
        "generatedAt": datetime.now(UTC).isoformat(),
        "benchmark": repo_relative(args.benchmark),
        "trainingManifest": repo_relative(args.training_manifest),
        "weakActions": list(WEAK_ACTIONS),
        "summary": {
            "uniqueCandidateSources": len(candidates),
            "reviewSources": review_count,
            "excludedSources": excluded_count,
            "contactSheets": len(contact_sheets),
        },
        "contactSheets": contact_sheets,
        "candidates": [asdict(candidate) for candidate in candidates],
    }
    json_path = args.output_dir / "queue.json"
    csv_path = args.output_dir / "queue.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    write_csv(csv_path, candidates)
    print(
        f"candidates={len(candidates)} review={review_count} excluded={excluded_count} "
        f"contact_sheets={len(contact_sheets)}"
    )
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
