from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np

from laboratory_monitoring.constants import (
    BLENDSHAPE_NAMES,
    EMOTION_CLASSES,
    EMOTION_METADATA_COLUMNS,
)


VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


def parse_args() -> argparse.Namespace:
    workspace = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build an emotion review queue from real experiment videos."
    )
    parser.add_argument(
        "--video-root",
        type=Path,
        action="append",
        default=None,
        help="Video file or directory to scan. Repeat for multiple roots.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=workspace
        / "projects"
        / "public"
        / "models"
        / "mediapipe"
        / "face_landmarker.task",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace / "ml" / "data" / "lab_monitor" / "emotion-review",
    )
    parser.add_argument("--sample-every", type=float, default=4.0)
    parser.add_argument("--max-per-video", type=int, default=24)
    parser.add_argument("--max-videos", type=int, default=24)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--minimum-face-size", type=float, default=0.055)
    return parser.parse_args()


def discover_videos(roots: Iterable[Path], max_videos: int) -> list[Path]:
    preferred_names = (
        "source_video_1080p.mp4",
        "source_video_720p.mp4",
        "source_720p_h264.mp4",
        "source_720p.mp4",
        "source.mp4",
    )
    candidates: set[Path] = set()
    for raw_root in roots:
        root = raw_root.resolve()
        if root.is_file() and root.suffix.lower() in VIDEO_SUFFIXES:
            candidates.add(root)
            continue
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            lower = path.name.lower()
            if "preview" in lower or "skeleton" in lower:
                continue
            candidates.add(path.resolve())

    def rank(path: Path) -> tuple[int, int, str]:
        try:
            preferred = preferred_names.index(path.name.lower())
        except ValueError:
            preferred = len(preferred_names)
        return preferred, -path.stat().st_size, str(path)

    selected: list[Path] = []
    source_keys: set[str] = set()
    for path in sorted(candidates, key=rank):
        key = path.parent.name
        if key in source_keys:
            continue
        source_keys.add(key)
        selected.append(path)
        if len(selected) >= max_videos:
            break
    return selected


def stable_split(path: Path, validation_ratio: float) -> str:
    digest = hashlib.sha256(str(path).encode("utf-8")).digest()
    value = int.from_bytes(digest[:4], "big") / 2**32
    return "val" if value < validation_ratio else "train"


def score_of(scores: dict[str, float], *names: str) -> float:
    values = [scores.get(name, 0.0) for name in names]
    return sum(values) / len(values) if values else 0.0


def suggested_label(scores: dict[str, float]) -> tuple[str, float]:
    smile = score_of(scores, "mouthSmileLeft", "mouthSmileRight")
    cheek = score_of(scores, "cheekSquintLeft", "cheekSquintRight")
    eye_wide = score_of(scores, "eyeWideLeft", "eyeWideRight")
    eye_squint = score_of(scores, "eyeSquintLeft", "eyeSquintRight")
    brow_down = score_of(scores, "browDownLeft", "browDownRight")
    mouth_press = score_of(scores, "mouthPressLeft", "mouthPressRight")
    nose = score_of(scores, "noseSneerLeft", "noseSneerRight")
    frown = score_of(scores, "mouthFrownLeft", "mouthFrownRight")
    brow_up = scores.get("browInnerUp", 0.0)
    jaw_open = scores.get("jawOpen", 0.0)
    mouth_shrug = scores.get("mouthShrugLower", 0.0)
    candidates = {
        "happy": smile * 0.72 + cheek * 0.28,
        "surprised": jaw_open * 0.42 + eye_wide * 0.32 + brow_up * 0.26,
        "tense": brow_down * 0.38 + eye_squint * 0.24 + mouth_press * 0.23 + nose * 0.15,
        "uncomfortable": frown * 0.55 + brow_up * 0.25 + mouth_shrug * 0.2,
    }
    label, score = max(candidates.items(), key=lambda item: item[1])
    return ("calm", max(0.0, 0.28 - score)) if score < 0.28 else (label, score)


def face_bounds(landmarks: object, width: int, height: int) -> tuple[int, int, int, int] | None:
    points = list(landmarks)
    if not points:
        return None
    xs = np.asarray([float(point.x) for point in points])
    ys = np.asarray([float(point.y) for point in points])
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    box_width = x_max - x_min
    box_height = y_max - y_min
    margin_x = box_width * 0.28
    margin_y = box_height * 0.38
    left = max(0, round((x_min - margin_x) * width))
    top = max(0, round((y_min - margin_y) * height))
    right = min(width, round((x_max + margin_x) * width))
    bottom = min(height, round((y_max + margin_y) * height))
    if right - left < 8 or bottom - top < 8:
        return None
    return left, top, right, bottom


def haar_confirms_face(
    cascade: cv2.CascadeClassifier, crop: np.ndarray
) -> bool:
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    minimum = max(28, round(min(gray.shape[:2]) * 0.28))
    detections = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(minimum, minimum),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return len(detections) > 0


def annotation_page(rows: list[dict[str, object]]) -> str:
    payload = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    classes = json.dumps(list(EMOTION_CLASSES), ensure_ascii=False)
    class_labels = json.dumps(
        {
            "calm": "平静",
            "happy": "愉悦",
            "surprised": "惊讶",
            "tense": "紧张",
            "uncomfortable": "不适/低落",
        },
        ensure_ascii=False,
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>表情候选标注</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: Arial, "Microsoft YaHei", sans-serif; background: #f3f5f7; color: #17202a; }}
    main {{ width: min(920px, 100%); min-height: 100vh; margin: auto; padding: 20px; display: grid; grid-template-rows: auto 1fr auto; gap: 16px; }}
    header {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
    h1 {{ margin: 0; font-size: 22px; }}
    #progress {{ color: #56616c; font-variant-numeric: tabular-nums; }}
    .viewer {{ min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) 260px; gap: 16px; align-items: center; }}
    .image-shell {{ height: min(65vh, 640px); background: #111820; display: grid; place-items: center; overflow: hidden; border-radius: 6px; }}
    img {{ width: 100%; height: 100%; object-fit: contain; }}
    aside {{ display: grid; gap: 12px; align-content: center; }}
    .meta {{ font-size: 14px; line-height: 1.6; overflow-wrap: anywhere; color: #49545f; }}
    .suggestion {{ padding: 10px 12px; border-left: 3px solid #2f7d68; background: #e7f3ef; font-size: 14px; }}
    .labels {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    button {{ min-height: 42px; border: 1px solid #c7ced5; border-radius: 5px; background: white; color: #17202a; font-size: 15px; cursor: pointer; }}
    button:hover {{ border-color: #3979b8; background: #edf5fc; }}
    button.active {{ border-color: #246c55; background: #dff0e9; font-weight: 700; }}
    .wide {{ grid-column: 1 / -1; }}
    footer {{ display: flex; justify-content: space-between; gap: 8px; }}
    footer div {{ display: flex; gap: 8px; }}
    .primary {{ background: #246c55; border-color: #246c55; color: white; padding-inline: 18px; }}
    @media (max-width: 720px) {{
      main {{ padding: 12px; }}
      .viewer {{ grid-template-columns: 1fr; align-content: start; }}
      .image-shell {{ height: 48vh; }}
      aside {{ align-content: start; }}
    }}
  </style>
</head>
<body>
<main>
  <header><h1>表情候选标注</h1><div id="progress"></div></header>
  <section class="viewer">
    <div class="image-shell"><img id="face" alt="待标注人脸"></div>
    <aside>
      <div class="meta" id="meta"></div>
      <div class="suggestion" id="suggestion"></div>
      <div class="labels" id="labels"></div>
    </aside>
  </section>
  <footer>
    <div><button id="previous" title="上一张">←</button><button id="next" title="下一张">→</button></div>
    <button id="export" class="primary">导出已标注 CSV</button>
  </footer>
</main>
<script>
const rows = {payload};
const classes = {classes};
const labels = {class_labels};
const featureNames = {json.dumps(list(BLENDSHAPE_NAMES))};
let index = 0;
const assignments = new Map(JSON.parse(localStorage.getItem('lab-emotion-labels-v1') || '[]'));
const face = document.querySelector('#face');
const progress = document.querySelector('#progress');
const meta = document.querySelector('#meta');
const suggestion = document.querySelector('#suggestion');
const labelsRoot = document.querySelector('#labels');

function save() {{ localStorage.setItem('lab-emotion-labels-v1', JSON.stringify([...assignments])); }}
function choose(label) {{ assignments.set(rows[index].sample_id, label); save(); render(); if (index < rows.length - 1) {{ index += 1; render(); }} }}
function render() {{
  const row = rows[index];
  const reviewed = rows.filter(item => assignments.has(item.sample_id)).length;
  face.src = row.image;
  progress.textContent = `${{index + 1}} / ${{rows.length}} · 已标 ${{reviewed}}`;
  meta.textContent = `${{row.split.toUpperCase()}} · ${{(row.timestamp_ms / 1000).toFixed(1)}} 秒 · ${{row.source_name}}`;
  suggestion.textContent = `模型建议：${{labels[row.suggested_label]}} ${{Math.round(row.suggested_score * 100)}}%`;
  labelsRoot.innerHTML = '';
  classes.forEach((label, labelIndex) => {{
    const button = document.createElement('button');
    button.textContent = `${{labelIndex + 1}}  ${{labels[label]}}`;
    button.className = assignments.get(row.sample_id) === label ? 'active' : '';
    button.addEventListener('click', () => choose(label));
    labelsRoot.appendChild(button);
  }});
  const skip = document.createElement('button');
  skip.textContent = '0  跳过';
  skip.className = 'wide';
  skip.addEventListener('click', () => choose('skip'));
  labelsRoot.appendChild(skip);
}}

function csvCell(value) {{ const text = String(value ?? ''); return /[",\n]/.test(text) ? `"${{text.replaceAll('"', '""')}}"` : text; }}
function exportCsv() {{
  const headers = ['source', 'split', 'label', 'timestamp_ms', 'face_index', ...featureNames];
  const reviewed = rows.filter(row => classes.includes(assignments.get(row.sample_id)));
  const lines = [headers.join(',')];
  reviewed.forEach(row => lines.push(headers.map(name => csvCell(name === 'label' ? assignments.get(row.sample_id) : row[name])).join(',')));
  const blob = new Blob(['\ufeff' + lines.join('\n') + '\n'], {{ type: 'text/csv;charset=utf-8' }});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'emotion-features-reviewed.csv';
  link.click();
  URL.revokeObjectURL(link.href);
}}
document.querySelector('#previous').addEventListener('click', () => {{ index = Math.max(0, index - 1); render(); }});
document.querySelector('#next').addEventListener('click', () => {{ index = Math.min(rows.length - 1, index + 1); render(); }});
document.querySelector('#export').addEventListener('click', exportCsv);
document.addEventListener('keydown', event => {{
  if (event.key >= '1' && event.key <= '5') choose(classes[Number(event.key) - 1]);
  if (event.key === '0') choose('skip');
  if (event.key === 'ArrowLeft') {{ index = Math.max(0, index - 1); render(); }}
  if (event.key === 'ArrowRight') {{ index = Math.min(rows.length - 1, index + 1); render(); }}
}});
render();
</script>
</body>
</html>
"""


def write_contact_sheet(
    output: Path, rows: list[dict[str, object]], columns: int = 4
) -> Path:
    tile_width = 260
    tile_height = 230
    rows_count = (len(rows) + columns - 1) // columns
    sheet = np.full(
        (rows_count * tile_height, columns * tile_width, 3), 244, dtype=np.uint8
    )
    for index, row in enumerate(rows):
        image = cv2.imread(str(output / str(row["image"])))
        if image is None:
            continue
        maximum_width = tile_width - 20
        maximum_height = tile_height - 52
        scale = min(maximum_width / image.shape[1], maximum_height / image.shape[0])
        resized = cv2.resize(
            image,
            (
                max(1, round(image.shape[1] * scale)),
                max(1, round(image.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        column = index % columns
        row_index = index // columns
        x = column * tile_width + (tile_width - resized.shape[1]) // 2
        y = row_index * tile_height + 8
        sheet[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        label = f"{index + 1:02d} {row['split']} {float(row['timestamp_ms']) / 1000:.1f}s"
        suggestion = f"suggested: {row['suggested_label']}"
        cv2.putText(
            sheet,
            label,
            (column * tile_width + 10, row_index * tile_height + tile_height - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 38, 46),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            suggestion,
            (column * tile_width + 10, row_index * tile_height + tile_height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (50, 95, 80),
            1,
            cv2.LINE_AA,
        )
    destination = output / "contact-sheet.jpg"
    if not cv2.imwrite(str(destination), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise RuntimeError(f"failed to write contact sheet: {destination}")
    return destination


def main() -> None:
    args = parse_args()
    if args.sample_every <= 0 or args.max_per_video <= 0 or args.max_videos <= 0:
        raise ValueError("sampling limits must be positive")
    if not 0 < args.validation_ratio < 0.5:
        raise ValueError("--validation-ratio must be between 0 and 0.5")
    roots = args.video_root or [
        Path(__file__).resolve().parent.parent / "datasets" / "simple-pendulum"
    ]
    videos = discover_videos(roots, args.max_videos)
    if not videos:
        raise ValueError("no source videos found")
    model = args.model.resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Face Landmarker model not found: {model}")
    output = args.output.resolve()
    crop_dir = output / "faces"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for stale_crop in crop_dir.glob("*.jpg"):
        stale_crop.unlink()
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    if face_cascade.empty():
        raise RuntimeError(f"failed to load face confirmation cascade: {cascade_path}")

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.45,
        min_face_presence_confidence=0.45,
        min_tracking_confidence=0.45,
        output_face_blendshapes=True,
    )

    rows: list[dict[str, object]] = []
    source_counts: Counter[str] = Counter()
    landmarker_timestamp_ms = 0
    with FaceLandmarker.create_from_options(options) as landmarker:
        for video_index, video in enumerate(videos):
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                continue
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            duration_s = frame_count / fps if fps > 0 and frame_count > 0 else 0
            split = stable_split(video, args.validation_ratio)
            timestamp_s = 0.0
            accepted = 0
            attempts = 0
            maximum_attempts = args.max_per_video * 8
            while (
                timestamp_s <= duration_s
                and accepted < args.max_per_video
                and attempts < maximum_attempts
            ):
                attempts += 1
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp_s * 1000)
                ok, frame = capture.read()
                if not ok:
                    timestamp_s += args.sample_every
                    continue
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                landmarker_timestamp_ms += max(1, round(args.sample_every * 1000))
                result = landmarker.detect_for_video(image, landmarker_timestamp_ms)
                if not result.face_landmarks or not result.face_blendshapes:
                    timestamp_s += args.sample_every
                    continue
                bounds = face_bounds(result.face_landmarks[0], width, height)
                if bounds is None:
                    timestamp_s += args.sample_every
                    continue
                left, top, right, bottom = bounds
                if ((right - left) * (bottom - top)) / (width * height) < args.minimum_face_size:
                    timestamp_s += args.sample_every
                    continue
                scores = {
                    item.category_name: float(item.score)
                    for item in result.face_blendshapes[0]
                    if item.category_name
                }
                suggestion, suggestion_score = suggested_label(scores)
                sample_id = f"video_{video_index:03d}_{round(timestamp_s * 1000):09d}"
                crop_path = crop_dir / f"{sample_id}.jpg"
                crop = frame[top:bottom, left:right]
                if not haar_confirms_face(face_cascade, crop):
                    timestamp_s += args.sample_every
                    continue
                if not cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError(f"failed to write face crop: {crop_path}")
                row: dict[str, object] = {
                    "sample_id": sample_id,
                    "image": crop_path.relative_to(output).as_posix(),
                    "source": str(video),
                    "source_name": video.parent.name,
                    "split": split,
                    "label": "",
                    "timestamp_ms": round(timestamp_s * 1000),
                    "face_index": 0,
                    "suggested_label": suggestion,
                    "suggested_score": round(suggestion_score, 7),
                }
                row.update({name: round(scores.get(name, 0.0), 7) for name in BLENDSHAPE_NAMES})
                rows.append(row)
                source_counts[f"{split}:{video.parent.name}"] += 1
                accepted += 1
                timestamp_s += args.sample_every
            capture.release()

    if not rows:
        raise ValueError("no sufficiently large faces were detected")
    queue_csv = output / "emotion-features-unreviewed.csv"
    fieldnames = [
        "sample_id",
        "image",
        *EMOTION_METADATA_COLUMNS,
        "source_name",
        "suggested_label",
        "suggested_score",
        *BLENDSHAPE_NAMES,
    ]
    with queue_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    page = output / "annotation.html"
    page.write_text(annotation_page(rows), encoding="utf-8")
    contact_sheet = write_contact_sheet(output, rows)
    summary = {
        "videosScanned": len(videos),
        "faceSamples": len(rows),
        "sourceCounts": dict(sorted(source_counts.items())),
        "queue": str(queue_csv),
        "annotationPage": str(page),
        "contactSheet": str(contact_sheet),
        "trainingDataCreated": False,
        "note": "Suggested labels are only a review aid and are not written as training labels.",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
