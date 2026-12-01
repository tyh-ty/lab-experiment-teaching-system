"""Universal v4.4 (5-seed Unified Model = v4.3 + Frozen Real33 Electricity KL Distillation).
Trains 5 seeds (identical architecture to v4.3 -> zero inference overhead!) and benchmarks against
v4.3 and separate specialists on confirm_v2 (20 fresh videos), Electricity Blind v1 & v2, and Wave 2/3 extra sets.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for sub in ("ml", "backend"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import ablate_universal_v43 as ab43
import ablate_universal_v44 as ab44
import run_confirm_v2 as confirm_v2
import run_real33_experiment as real33
import run_wave2_wetlab as w2
import run_wave3_all as w3
import train_universal_semantic_model as semantic
import train_universal_v4 as v4

OUT_ROOT = ROOT / "output/universal-v4.4-20261128"
DILATIONS = (1, 2, 4, 8, 16)
STEPS = 1200
LR = 3e-4
WD = 1e-2
TMSE_WEIGHT = 0.15
KD_TEMP = 2.0
KD_WEIGHT = 0.25 * (KD_TEMP * KD_TEMP)
SEEDS = (20261102, 20261103, 20261104, 20261105, 20261106)


def train_5seed_v44(
    by_exp: dict[str, list[dict[str, Any]]],
    sim_items: list[dict[str, Any]],
    teacher_map: dict[str, np.ndarray],
    classes: list[str],
    device: torch.device,
) -> list[ab44.UniversalV44Net]:
    exp_ids = sorted(k for k in by_exp if by_exp[k])
    cls_weights = ab44.compute_weights(by_exp, len(classes), device, soft=False)
    models: list[ab44.UniversalV44Net] = []
    for s_idx, seed in enumerate(SEEDS):
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        model = ab44.UniversalV44Net(len(classes), dilations=DILATIONS, with_boundary=False).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
        model.train()
        for _ in range(STEPS):
            xb, yb, mb, tpb, thb = ab44.sample_batch_with_teacher(
                rng, exp_ids, by_exp, sim_items, teacher_map, len(classes)
            )
            xt = torch.from_numpy(xb).to(device)
            yt = torch.from_numpy(yb).to(device)
            mt = torch.from_numpy(mb).to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(xt, mt)
            masked_logits = logits.masked_fill(mt.unsqueeze(1) <= 0.5, -1e4)
            ce = F.cross_entropy(masked_logits.reshape(-1, len(classes)), yt.reshape(-1), weight=cls_weights, ignore_index=-100)

            logp = F.log_softmax(masked_logits, dim=-1)
            diff = torch.clamp(logp[:, 1:, :] - logp[:, :-1, :], min=-4.0, max=4.0)
            valid_pair = ((yt[:, 1:] != -100) & (yt[:, :-1] != -100)).float().unsqueeze(-1)
            allowed_f = (mt.unsqueeze(1) > 0.5).float()
            tmse = ((diff ** 2) * valid_pair * allowed_f).sum() / (valid_pair * allowed_f).sum().clamp_min(1.0)
            loss = ce + TMSE_WEIGHT * tmse

            tht = torch.from_numpy(thb).to(device)
            if tht.sum() > 0:
                tpt = torch.from_numpy(tpb).to(device)
                t_soft = (tpt.clamp_min(1e-6) ** (1.0 / KD_TEMP)) * allowed_f
                t_soft = t_soft / t_soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                s_logp = F.log_softmax(masked_logits / KD_TEMP, dim=-1)
                kl_per_win = (t_soft * (t_soft.clamp_min(1e-8).log() - s_logp) * allowed_f).sum(dim=-1)
                kd_loss = (kl_per_win * tht).sum() / tht.sum().clamp_min(1.0)
                loss = loss + KD_WEIGHT * kd_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        models.append(model)
        print(f"[Train V4.4] seed={s_idx} (seed={seed}) done in {time.perf_counter()-t0:.1f}s (last loss={float(loss.item()):.4f})", flush=True)
    return models


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(semantic.ACTIONS)
    by_exp, sim_items, mean, std = v4.load_all_training_data(classes, device)
    teacher_map = ab44.cache_real33_teacher_probs(by_exp["electricity"], classes, device)
    models = train_5seed_v44(by_exp, sim_items, teacher_map, classes, device)

    for idx, mdl in enumerate(models):
        torch.save(mdl.state_dict(), OUT_ROOT / f"member-{idx}.pt")
    np.savez_compressed(OUT_ROOT / "norm.npz", mean=mean, std=std)
    (OUT_ROOT / "config.json").write_text(
        json.dumps({"actions": classes, "arch": "universal_v4_4_kd", "dilations": list(DILATIONS), "seeds": list(SEEDS)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    c2_rep = json.loads((confirm_v2.OUT_ROOT / "confirm_v2_report.json").read_text(encoding="utf-8"))["by_experiment"]
    v43_rep = json.loads((ROOT / "output/universal-v4.3-20261128/universal_v4_3_report.json").read_text(encoding="utf-8"))
    c2_recs = confirm_v2.load_confirm_records()

    results: dict[str, Any] = {"confirm_v2": {}, "electricity_blind": {}, "extra_blind": {}}
    print("\n=== UNIVERSAL v4.4 (5-seed, Real33 KD) vs v4.3 vs 4 SPECIALISTS (confirm_v2) ===")
    print(f"{'Experiment':15s} | {'Model':18s} | {'WinAcc':>7s} {'MacF1':>7s} {'GrdStp':>7s} {'F1@.25':>7s} {'F1@.50':>7s} {'Edit':>7s}")
    print("-" * 92)
    avg_spec, avg_v43, avg_v44 = [], [], []
    for exp_id in ("parallelogram", "hooke_spring", "dna", "thermodynamics", "titration", "microscope"):
        r44 = v4.eval_on_records(models, exp_id, c2_recs[exp_id], confirm_v2.FEAT_DIR, classes, mean, std, device)
        r43 = v43_rep["confirm_v2"][exp_id]["universal_v4_3"]
        rspec = c2_rep[exp_id]["packaged_specialist"]
        results["confirm_v2"][exp_id] = {"routed_specialist": rspec, "universal_v4_3": r43, "universal_v4_4": r44}
        avg_spec.append(rspec); avg_v43.append(r43); avg_v44.append(r44)
        for label, row in results["confirm_v2"][exp_id].items():
            print(f"{exp_id:15s} | {label:18s} | {row['window_acc']:7.2%} {row['macro_f1']:7.2%} {row['grounded_step']:7.2%} {row['f1@0.25']:7.2%} {row['f1@0.50']:7.2%} {row['edit']:7.2%}")

    print("-" * 92)
    for label, arr in (("MACRO-AVG 4-specs", avg_spec), ("MACRO-AVG ONE v4.3", avg_v43), ("MACRO-AVG ONE v4.4", avg_v44)):
        print(
            f"{'6-EXP AVERAGE':15s} | {label:18s} | "
            f"{np.mean([r['window_acc'] for r in arr]):7.2%} "
            f"{np.mean([r['macro_f1'] for r in arr]):7.2%} "
            f"{np.mean([r['grounded_step'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.25'] for r in arr]):7.2%} "
            f"{np.mean([r['f1@0.50'] for r in arr]):7.2%} "
            f"{np.mean([r['edit'] for r in arr]):7.2%}"
        )

    elec_b1 = v4._load_elec_blind_recs(real33.ANN_BLIND_V1)
    r_eb1 = v4.eval_on_records(models, "electricity", elec_b1, real33.FEAT_BLIND_V1, classes, mean, std, device)
    results["electricity_blind"]["blind_v1"] = r_eb1
    print(f"\n{'elec_blind_v1':15s} | {'universal_v4_4':18s} | {r_eb1['window_acc']:7.2%} {r_eb1['macro_f1']:7.2%} {r_eb1['grounded_step']:7.2%} {r_eb1['f1@0.25']:7.2%} {r_eb1['f1@0.50']:7.2%} {r_eb1['edit']:7.2%} | wire={r_eb1['per_class_f1'].get('wire_connect',0):.2%} adj={r_eb1['per_class_f1'].get('adjust_instrument',0):.2%}")

    w2_recs = w2.load_wave2_records()
    w3_by = w3.load_wave3_records()
    extras = [
        ("organic", [r for r in w3_by["organic"] if r["split"] == "blind"], w3.FEAT_DIR),
        ("redox", [r for r in w2_recs if r["experiment"] == "redox" and r["split"] == "blind"], w2.FEAT_DIR),
        ("precipitation", [r for r in w2_recs if r["experiment"] == "precipitation" and r["split"] == "blind"], w2.FEAT_DIR),
        ("enzyme", [r for r in w2_recs if r["experiment"] == "enzyme" and r["split"] == "blind"], w2.FEAT_DIR),
        ("cell", w3_by["cell"], w3.FEAT_DIR),
        ("optics", w3_by["optics"], w3.FEAT_DIR),
    ]
    print("\n=== EXTRA UNSEEN SETS (v4.4) ===")
    for exp_id, recs, fdir in extras:
        r = v4.eval_on_records(models, exp_id, recs, fdir, classes, mean, std, device)
        results["extra_blind"][exp_id] = r
        print(f"{exp_id:15s} | {'universal_v4_4':18s} | {r['window_acc']:7.2%} {r['macro_f1']:7.2%} {r['grounded_step']:7.2%} {r['f1@0.25']:7.2%} {r['f1@0.50']:7.2%} {r['edit']:7.2%}")

    (OUT_ROOT / "universal_v4_4_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
