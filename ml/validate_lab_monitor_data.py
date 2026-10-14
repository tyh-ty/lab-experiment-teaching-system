from __future__ import annotations

import argparse
import json
from pathlib import Path

from laboratory_monitoring.dataset_validation import (
    audit_emotion_features,
    audit_safety_dataset,
    safety_audit_dict,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate laboratory monitoring datasets.")
    parser.add_argument("--emotion-features", type=Path)
    parser.add_argument("--safety-data", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.emotion_features is None and args.safety_data is None:
        raise ValueError("provide --emotion-features, --safety-data, or both")
    result: dict[str, object] = {"valid": True}
    if args.emotion_features is not None:
        result["emotion"] = audit_emotion_features(args.emotion_features)
    if args.safety_data is not None:
        result["safety"] = safety_audit_dict(audit_safety_dataset(args.safety_data))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

