"""Install the exact local action assets declared by the runtime registry.

Model binaries are distributed separately from Git, like the existing YOLO
and MediaPipe weights. No downloads or unverified candidate selection occur.
"""

import hashlib
import json
import shutil
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    models = root / "backend" / "models"
    registry = json.loads((models / "actions" / "registry.json").read_text(encoding="utf-8"))
    for entry in registry.values():
        directory = models / entry["directory"]
        config = json.loads((directory / "action-config.json").read_text(encoding="utf-8"))
        for filename, asset in config["assets"].items():
            destination = directory / filename
            if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == asset["sha256"]:
                print(f"Verified {destination.relative_to(root)}")
                continue
            source = root / asset["source"]
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != asset["sha256"]:
                raise ValueError(f"Missing or mismatched model asset: {source}")
            shutil.copyfile(source, destination)
            print(f"Installed {destination.relative_to(root)}")


if __name__ == "__main__":
    main()
