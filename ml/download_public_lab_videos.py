"""Download reviewed public lab videos for local research and cache their 5 FPS frames.

Video-only streams are enough for the action model. Requests are spaced out because
the site rate-limits. Each video keeps its source in SOURCE.txt, as in datasets/ops-public.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "datasets/public-20261031"
MAX_SECONDS = 1500


def extract_frames(video: Path, frames: Path) -> int:
    frames.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 5:
        raise ValueError(f"Unusable frame rate in {video}")
    index, saved = 0, 0
    while capture.grab():
        if index / fps + 1e-6 >= saved / 5:
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"Unreadable frame in {video}")
            cv2.imwrite(str(frames / f"frame_{saved:06d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
            saved += 1
        index += 1
    capture.release()
    return saved


def download(experiment: str, url: str, pause: int) -> None:
    identifier = url.rstrip("/").split("/")[-1].split("?")[0]
    directory = OUTPUT / experiment / identifier
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / "frames_5fps").glob("frame_*.jpg")):
        return
    command = ["yt-dlp", "--no-warnings", "--no-playlist", "--retries", "3", "--limit-rate", "2M",
               "-f", "bv*[height<=480][vcodec^=avc]/bv*[height<=480]/b[height<=480]/bv*/b",
               "--match-filter", f"duration<{MAX_SECONDS}", "-o", str(directory / "source.%(ext)s"), url]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    videos = [path for path in directory.glob("source.*") if path.suffix not in {".part", ".ytdl"}]
    if done.returncode or not videos:
        print("failed", experiment, identifier, done.stderr[-160:], flush=True)
        time.sleep(pause * 4)
        return
    (directory / "SOURCE.txt").write_text(f"{url}  公开教学视频，仅本地研究使用\n", encoding="utf-8")
    print("ok", experiment, identifier, extract_frames(videos[0], directory / "frames_5fps"), flush=True)
    time.sleep(pause)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True, help="JSON: experiment -> video URLs")
    parser.add_argument("--pause", type=int, default=45)
    args = parser.parse_args()
    for experiment, urls in json.loads(args.list.read_text(encoding="utf-8")).items():
        for url in urls:
            download(experiment, url, args.pause)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
