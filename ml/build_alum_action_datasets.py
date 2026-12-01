"""Build alum-preparation action datasets from raw videos and reviewed segment CSVs.

Each output dataset matches the layout the action trainer already reads
(frames_5fps, mediapipe_action_lite_hands, action_segments.csv), so the alum
model is trained and served by the same pipeline as the pendulum model.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from prepare_universal_action_training import extract_video
from universal_action_slots import MODEL_ACTION_SLOT_COUNT

ALUM_ACTION_LABELS = [
    "称量",
    "加液溶解搅拌",
    "加热",
    "抽滤",
    "pH试纸检测",
    "晶体转移收集",
]
# Draft annotations use these ids; 0 (查看实验单) is excluded from training.
SOURCE_CLASS_TO_ACTION = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/alum/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/alum"))
    return parser.parse_args()


def read_draft_segments(path: Path) -> list[dict[str, object]]:
    """Read `start,end,class,description` rows and map them to action slots."""
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row:
                continue
            start, end, source_class = float(row[0]), float(row[1]), int(row[2])
            if not 0 <= start < end:
                raise ValueError(f"{path}:{line_number} invalid time range {start}-{end}")
            if source_class not in SOURCE_CLASS_TO_ACTION:
                continue
            action_index = SOURCE_CLASS_TO_ACTION[source_class]
            rows.append(
                {
                    "start_s": start,
                    "end_s": end,
                    "step_label": f"实验步骤{action_index + 1}",
                    "source_action": ALUM_ACTION_LABELS[action_index],
                    "source_action_index": action_index,
                    "source_action_count": len(ALUM_ACTION_LABELS),
                    "slot_index": action_index,
                    "description": row[3] if len(row) > 3 else "",
                    "review_status": "AI起草，待人工抽查",
                }
            )
    rows.sort(key=lambda item: float(item["start_s"]))
    for left, right in zip(rows, rows[1:]):
        if float(left["end_s"]) > float(right["start_s"]):
            raise ValueError(f"{path} has overlapping segments at {right['start_s']}")
    if not rows:
        raise ValueError(f"{path} has no trainable segments")
    return rows


def main() -> None:
    args = parse_args()
    if len(ALUM_ACTION_LABELS) != MODEL_ACTION_SLOT_COUNT:
        raise RuntimeError("alum labels must map one-to-one onto model action slots")
    root = args.root.resolve()
    labels_dir = args.labels_dir.resolve()
    raw_dir = (root / args.raw_dir).resolve()
    output_dir = (root / args.output_dir).resolve()
    pose_model = root / "backend" / "models" / "pose_landmarker.task"
    hand_model = root / "backend" / "models" / "hand_landmarker.task"
    for label_file in sorted(labels_dir.glob("*.csv")):
        video_id = label_file.stem
        source = raw_dir / f"{video_id}.mp4"
        if not source.is_file():
            raise FileNotFoundError(source)
        segments = read_draft_segments(label_file)
        dataset_dir = output_dir / video_id
        dataset_dir.mkdir(parents=True, exist_ok=True)
        sampled = extract_video(source, dataset_dir, pose_model, hand_model)
        with (dataset_dir / "action_segments.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(segments[0]))
            writer.writeheader()
            writer.writerows(segments)
        (dataset_dir / "dataset-info.json").write_text(
            json.dumps(
                {
                    "experiment": "chemistry-alum-preparation",
                    "actionLabels": ALUM_ACTION_LABELS,
                    "sourceVideo": source.name,
                    "sampledFrames": sampled,
                    "segments": len(segments),
                    "note": "单次实验拆成的四段手持视频之一，仅用于演示版模型",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"{video_id}: frames={sampled} segments={len(segments)}", flush=True)


if __name__ == "__main__":
    main()
