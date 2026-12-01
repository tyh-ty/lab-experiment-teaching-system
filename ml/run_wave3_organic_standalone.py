"""Standalone organic specialist (74 frozen base + 7 organic train) using already-cached Wave 3 features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import run_wave3_all as w3
import train_universal_electricity_round as elec_round
import train_universal_semantic_model as semantic

OUT_ROOT = w3.OUT_ROOT
ORG_DIR = OUT_ROOT / "organic_standalone_heads"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp = w3.load_wave3_records()
    org_recs = by_exp["organic"]
    org_train = [r for r in org_recs if r["split"] == "train"]
    org_blind = [r for r in org_recs if r["split"] == "blind"]

    if not ((ORG_DIR / "universal-v3/member-4.safetensors").is_file() and (ORG_DIR / "dino-candidate/dinohand-member-4.safetensors").is_file()):
        backbone = elec_round.LazyBackbone(semantic.BACKBONE, device)
        try:
            ann_train, _, pend_train, _ = elec_round.load_frozen_dataset(backbone, device)
        finally:
            backbone.release()
        frozen_train = ann_train + pend_train
        org_dicts = w3._make_video_dicts(org_train, w3.FEAT_DIR, classes, "wave3")
        inp = elec_round.DinoInputs()
        inp.add_many(frozen_train, elec_round.FROZEN_DINO_FEATURES)
        inp.add_many(org_dicts, w3.FEAT_DIR / "dino")
        elec_round.train_after_models(
            frozen_train + org_dicts,
            inp,
            device,
            seeds_count=5,
            output_dir=OUT_ROOT,
            save_model_subdir="organic_standalone_heads",
        )

    res = {
        "before_universal": w3._eval_group(org_blind, w3.FEAT_DIR, "organic", classes, device, use_universal_mstcn=True),
        "after_organic_standalone_thr": w3._eval_group(org_blind, w3.FEAT_DIR, "organic", classes, device, heads_dir=ORG_DIR, decoder="threshold"),
        "after_organic_standalone_vit": w3._eval_group(org_blind, w3.FEAT_DIR, "organic", classes, device, heads_dir=ORG_DIR, decoder="viterbi"),
    }
    (OUT_ROOT / "organic_standalone_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== STANDALONE ORGANIC SPECIALIST (7 train / 2 unseen blind) ===", flush=True)
    for k, r in res.items():
        print(f"{k:30s} | WinAcc={r['window_acc']:6.2%} MacF1={r['macro_f1']:6.2%} GrdStp={r['grounded_step']:6.2%} F1@.25={r['f1@0.25']:6.2%} F1@.50={r['f1@0.50']:6.2%} Edit={r['edit']:6.2%}", flush=True)


if __name__ == "__main__":
    main()
