"""Exercise the installed temporal pipeline against a real local video.

Usage: python tools/verify_action_video.py path/to/video.mp4
The report is an engineering smoke check, not a model accuracy benchmark.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from action_recognition import ActionRecognizer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    result = ActionRecognizer('mechanics').analyze_video(args.video,
        progress=lambda percent, message: print(f'{percent}% {message}', flush=True))
    result['elapsedSeconds'] = round(time.monotonic() - started, 2)
    print(json.dumps({key: result[key] for key in ('scoringStatus', 'overallScore', 'recognitionCoverage', 'elapsedSeconds')}, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
