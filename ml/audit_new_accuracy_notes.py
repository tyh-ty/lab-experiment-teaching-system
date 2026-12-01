"""Print the new accuracyNote for every frontend experiment after the fix."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import experiment_evaluation as ev

EXPS = [
    "parallelogram", "hooke_spring", "dna", "thermodynamics", "titration",
    "microscope", "optics", "redox", "organic", "precipitation", "enzyme", "cell",
    "mechanics", "electricity", "alum_preparation",
    "hydra_acid", "hydra_anesthesia", "planaria_cutting", "chromatography",
]

print(f"{'Experiment':20s}  accuracyNote")
print("-" * 100)
for exp in EXPS:
    proto = ev.build_protocol(exp)
    note = proto.get("accuracyNote") or "(None)"
    print(f"{exp:20s}  {note}")
