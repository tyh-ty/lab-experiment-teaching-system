"""Run an existing ml/ script with the CUDA memory share capped (shared GPU).

Usage: python ml/tier1_capped.py <fraction> <script.py> [script args...]
Only sets torch.cuda.set_per_process_memory_fraction before handing over to the script.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import torch


def main() -> None:
    fraction, script, *rest = sys.argv[1:]
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    path = Path(script).resolve()
    sys.path.insert(0, str(path.parent))
    sys.argv = [str(path), *rest]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
