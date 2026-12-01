"""独立复核"准确率"评测口径：复现、聚类不确定性、类别基线、时间容差与选择噪声。

只读既有产物（缓存的逐窗口概率、冻结划分、既往报告 JSON），不训练、不改标注、
不改他人文件、不写他人 output 目录。产物写 output/accuracy-caliber-dsh-20261102/。

复核项：
1. 复现：用冻结划分 + 缓存概率重算各口径准确率，与既有报告数字逐项比对。
2. 聚类：窗口高度重叠，按视频（来源）做 cluster bootstrap，给出提升的置信区间。
3. 类别基线：多数类/背景基线与逐类样本量，判断准确率有多少来自类别不平衡。
4. 时间容差：把预测整体平移 ±k 个窗口，量化标注边界抖动对准确率的影响。
5. 选择噪声：同一留出集上已扫过的候选配置对指标的影响幅度。
6. 步骤级：按视频聚类的步骤一致率区间与"好/坏一步"的分辨力。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

import audit_v3_dino_blend as audit
import hand_reliability_gate as gate
import train_universal_semantic_model as semantic
from predict_universal_video import restrict
from train_temporal_segmentation import SUSPECT_SOURCES, allowed_for

CACHE = ROOT / "output/blend-hardening-20261102-antigravity/window_probabilities.npz"
ROUTE_DIR = ROOT / "output/conservative-route-20261102-codex"
BASELINE = ROOT / "output/blend-audit-20261102-claude/report.json"
WEIGHT_SWEEP = ROOT / "output/blend-audit-20261102-claude/weight-sweep.json"
SPLIT = ROOT / "output/dataset-audit-20261102-claude/split.csv"
ACTIONS = semantic.ACTIONS
REPS = 4000
SEED = 20261102
SHIFT_SECONDS = (-5.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0)


def accuracy(y: np.ndarray, predicted: np.ndarray) -> float:
    return float((predicted == y).mean())


def macro_recall(y: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean([(predicted[y == c] == c).mean() for c in sorted(set(y.tolist()))]))


def pooled(y: np.ndarray, p: np.ndarray) -> dict:
    return {"windows": len(y), "correct": int((p.argmax(1) == y).sum()),
            "accuracy": accuracy(y, p.argmax(1)), "macro_recall": macro_recall(y, p.argmax(1))}


def cluster_bootstrap(pairs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], key: str) -> dict:
    """pairs[video] = (truth, v3_prob, route_prob)；按视频重采样，pooled 准确率差值。"""
    names = sorted(pairs)
    rng = np.random.default_rng(SEED)
    deltas, base, cand = [], [], []
    for _ in range(REPS):
        pick = rng.integers(0, len(names), len(names))
        y = np.concatenate([pairs[names[i]][0] for i in pick])
        v3 = np.concatenate([pairs[names[i]][1] for i in pick])
        rt = np.concatenate([pairs[names[i]][2] for i in pick])
        b = accuracy(y, v3.argmax(1))
        c = accuracy(y, rt.argmax(1))
        base.append(b)
        cand.append(c)
        deltas.append(c - b)
    deltas = np.asarray(deltas)
    return {"scope": key, "videos": len(names), "reps": REPS,
            "delta_mean_pp": round(float(deltas.mean()) * 100, 4),
            "delta_ci95_pp": [round(float(np.percentile(deltas, 2.5)) * 100, 4),
                              round(float(np.percentile(deltas, 97.5)) * 100, 4)],
            "delta_p_le_0": round(float((deltas <= 0).mean()), 4),
            "v3_ci95_pp": [round(float(np.percentile(base, 2.5)) * 100, 4),
                           round(float(np.percentile(base, 97.5)) * 100, 4)],
            "route_ci95_pp": [round(float(np.percentile(cand, 2.5)) * 100, 4),
                              round(float(np.percentile(cand, 97.5)) * 100, 4)]}


def shift_curve(y: np.ndarray, p: np.ndarray, times: np.ndarray) -> dict:
    if len(times) > 1 and np.all(np.diff(times) > 0):
        step = float(np.median(np.diff(times)))
    else:
        step = 0.1
    pred = p.argmax(1)
    out = {"seconds_per_window": round(step, 4)}
    for seconds in SHIFT_SECONDS:
        k = round(seconds / step)
        idx = np.clip(np.arange(len(y)) + k, 0, len(y) - 1)
        out[f"{seconds:+.0f}s"] = round(accuracy(y, pred[idx]), 4)
    return out


def runs(labels: np.ndarray) -> int:
    if not len(labels):
        return 0
    return int(1 + (np.diff(labels) != 0).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    torch.set_num_threads(2)
    semantic.rgb_features = gate.cached_rgb

    _, av = semantic.annotated_videos(None, device)
    _, pv = semantic.pendulum_videos(None, device)
    with SPLIT.open(encoding="utf-8-sig", newline="") as stream:
        frozen = {row["video_id"]: row for row in csv.DictReader(stream)}
    tests = av + pv
    assert {v["id"] for v in tests} == {k for k, r in frozen.items() if r["split"] == "heldout"}, "heldout set drift"

    route = json.loads((ROUTE_DIR / "evaluation/report.json").read_text(encoding="utf-8"))
    base_report = json.loads(BASELINE.read_text(encoding="utf-8"))

    # ---- 1. 取概率：v3 来自缓存，route 来自本次评测产物，逐窗口对齐真值 ----
    with np.load(CACHE, allow_pickle=False) as cache:
        v3 = {v["id"]: cache[f"test_{v['id']}_v3"].astype(np.float64) for v in tests}
    with np.load(ROUTE_DIR / "evaluation/predictions.npz", allow_pickle=False) as saved:
        rt = {v["id"]: saved[f"{v['id']}__windows"].astype(np.float64) for v in tests}
    for v in tests:
        assert v3[v["id"]].shape == (len(v["labels"]), len(ACTIONS)), f"v3 shape {v['id']}"
        assert rt[v["id"]].shape == (len(v["labels"]), len(ACTIONS)), f"route shape {v['id']}"
        assert np.allclose(rt[v["id"]].sum(1), 1, atol=1e-4), f"route not normalized {v['id']}"

    clean_pendulum = [v for v in pv if v["source"] not in SUSPECT_SOURCES]
    independent = [v for v in av if v["id"] != semantic.SAME_SESSION]
    steps_map = audit.steps.EXPERIMENT_BY_VIDEO
    mapped = [v for v in independent if v["id"] in steps_map]
    scopes = {
        "pendulum_6": (pv, "bench"),
        "pendulum_4": (clean_pendulum, "bench"),
        "other_16": (av, "raw"),
        "other_15": (independent, "raw"),
        "page_13": (mapped, "page"),
    }

    def masked(scope: str, v: dict, p: np.ndarray) -> np.ndarray:
        kind = scopes[scope][1]
        if kind == "bench":
            return audit.bench_mask(p)
        if kind == "page":
            return restrict(p, ACTIONS, allowed_for(steps_map[v["id"]]))
        return p

    pairs: dict[str, dict] = {}
    reproduce: dict[str, dict] = {}
    for scope, (videos, _) in scopes.items():
        pairs[scope] = {}
        y_all = np.concatenate([v["labels"] for v in videos])
        p3_all = np.concatenate([masked(scope, v, v3[v["id"]]) for v in videos])
        pr_all = np.concatenate([masked(scope, v, rt[v["id"]]) for v in videos])
        for v in videos:
            pairs[scope][v["id"]] = (v["labels"], masked(scope, v, v3[v["id"]]), masked(scope, v, rt[v["id"]]))
        reproduce[scope] = {"v3_recomputed": pooled(y_all, p3_all), "route_recomputed": pooled(y_all, pr_all)}

    # 与既有报告逐项比对
    claims = {
        "v3_pendulum_6": (reproduce["pendulum_6"]["v3_recomputed"]["accuracy"], base_report["v3"]["pendulum"]["accuracy"]),
        "v3_pendulum_4": (reproduce["pendulum_4"]["v3_recomputed"]["accuracy"], base_report["v3"]["pendulum_clean"]["accuracy"]),
        "v3_other_15": (reproduce["other_15"]["v3_recomputed"]["accuracy"], base_report["v3"]["other"]["accuracy"]),
        "v3_other_16_vs_report": (reproduce["other_16"]["v3_recomputed"]["accuracy"], 0.514290),
        "v3_page_13": (reproduce["page_13"]["v3_recomputed"]["accuracy"], base_report["v3"]["page"]["accuracy"]),
        "route_pendulum_6": (reproduce["pendulum_6"]["route_recomputed"]["accuracy"], route["metrics"]["pendulum_all"]["accuracy"]),
        "route_pendulum_4": (reproduce["pendulum_4"]["route_recomputed"]["accuracy"], route["metrics"]["pendulum_clean"]["accuracy"]),
        "route_other_16": (reproduce["other_16"]["route_recomputed"]["accuracy"], route["metrics"]["other_all"]["accuracy"]),
        "route_other_15": (reproduce["other_15"]["route_recomputed"]["accuracy"], route["metrics"]["other_clean"]["accuracy"]),
        "route_page_13": (reproduce["page_13"]["route_recomputed"]["accuracy"], route["metrics"]["page_other"]["accuracy"]),
    }
    reproduce_check = {k: {"recomputed": round(float(a), 10), "reported": round(float(b), 10),
                           "match": bool(abs(a - b) < 1e-6)} for k, (a, b) in claims.items()}

    # ---- 2. 聚类不确定性 ----
    bootstrap = {scope: cluster_bootstrap(pairs[scope], scope) for scope in scopes}

    per_video = {}
    for scope, (videos, _) in scopes.items():
        rows = []
        for v in videos:
            y, p3, pr = pairs[scope][v["id"]]
            rows.append({"video": v["id"], "windows": len(y), "runs": runs(y),
                         "v3": round(accuracy(y, p3.argmax(1)), 4),
                         "route": round(accuracy(y, pr.argmax(1)), 4),
                         "delta_pp": round((accuracy(y, pr.argmax(1)) - accuracy(y, p3.argmax(1))) * 100, 4)})
        rows.sort(key=lambda r: -r["windows"])
        up = sum(1 for r in rows if r["delta_pp"] > 0)
        down = sum(1 for r in rows if r["delta_pp"] < 0)
        per_video[scope] = {"rows": rows, "videos_better": up, "videos_worse": down,
                            "videos_tied": len(rows) - up - down,
                            "windows_per_run": round(float(np.mean([len(v["labels"]) / max(runs(v["labels"]), 1) for v in videos])), 2)}

    effective = {scope: {"videos": len(scopes[scope][0]),
                         "windows": int(sum(len(v["labels"]) for v in scopes[scope][0])),
                         "truth_runs": int(sum(runs(v["labels"]) for v in scopes[scope][0]))}
                 for scope in scopes}
    for scope, item in effective.items():
        item["windows_per_run"] = round(item["windows"] / max(item["truth_runs"], 1), 2)

    # ---- 3. 类别分布与多数类基线 ----
    def class_profile(videos: list[dict]) -> dict:
        y = np.concatenate([v["labels"] for v in videos])
        counts = np.bincount(y, minlength=len(ACTIONS))
        support = {ACTIONS[i]: int(c) for i, c in enumerate(counts) if c}
        top = int(counts.argmax())
        per_video_major = []
        for v in videos:
            c = np.bincount(v["labels"], minlength=len(ACTIONS))
            per_video_major.append(float(c.max() / c.sum()))
        return {"windows": len(y), "classes_present": len(support),
                "top_class": ACTIONS[top], "top_class_share": round(float(counts[top] / counts.sum()), 4),
                "always_top_class_accuracy": round(float(counts[top] / counts.sum()), 4),
                "mean_per_video_majority_accuracy": round(float(np.mean(per_video_major)), 4),
                "classes_under_30_windows": sorted([k for k, c in support.items() if c < 30]),
                "support": dict(sorted(support.items(), key=lambda kv: -kv[1]))}

    imbalance = {scope: class_profile(scopes[scope][0]) for scope in scopes}

    # ---- 4. 时间容差 ----
    tolerance = {}
    for scope in ("pendulum_6", "other_15", "page_13"):
        curves = []
        for v in scopes[scope][0]:
            y, p3, _ = pairs[scope][v["id"]]
            curves.append(shift_curve(y, p3, v["times"]))
        keys = [k for k in curves[0] if k.endswith("s") and k != "seconds_per_window"]
        agg = {k: round(float(np.mean([c[k] for c in curves])), 4) for k in keys}
        tolerance[scope] = {"mean_accuracy_by_shift": agg,
                            "seconds_per_window": curves[0]["seconds_per_window"],
                            "drop_at_1s": round(agg["+0s"] - max(agg["-1s"], agg["+1s"]), 4),
                            "drop_at_3s": round(agg["+0s"] - max(agg["-3s"], agg["+3s"]), 4),
                            "drop_at_5s": round(agg["+0s"] - max(agg["-5s"], agg["+5s"]), 4)}

    # ---- 4b. 逐类召回与"涨在一个视频上"的成因 ----
    per_class = {}
    for scope in ("other_15", "page_13", "pendulum_4"):
        y = np.concatenate([pairs[scope][v["id"]][0] for v in scopes[scope][0]])
        p3 = np.concatenate([pairs[scope][v["id"]][1] for v in scopes[scope][0]])
        pr = np.concatenate([pairs[scope][v["id"]][2] for v in scopes[scope][0]])
        table = {}
        for c in sorted(set(y.tolist())):
            mask = y == c
            table[ACTIONS[c]] = {"support": int(mask.sum()),
                                 "v3_recall": round(float((p3[mask].argmax(1) == c).mean()), 4),
                                 "route_recall": round(float((pr[mask].argmax(1) == c).mean()), 4)}
        per_class[scope] = table

    def video_detail(video_id: str, scope: str) -> dict:
        y, p3, pr = pairs[scope][video_id]
        out = {"truth": {}, "v3_pred": {}, "route_pred": {}, "windows": len(y),
               "runs": runs(y),
               "v3_macro_recall": round(macro_recall(y, p3.argmax(1)), 4),
               "route_macro_recall": round(macro_recall(y, pr.argmax(1)), 4),
               "v3_accuracy": round(accuracy(y, p3.argmax(1)), 4),
               "route_accuracy": round(accuracy(y, pr.argmax(1)), 4)}
        for name, pred in (("truth", y), ("v3_pred", p3.argmax(1)), ("route_pred", pr.argmax(1))):
            counts = np.bincount(pred, minlength=len(ACTIONS))
            out[name] = {ACTIONS[i]: int(c) for i, c in enumerate(counts) if c}
        top = max(out["route_pred"].values())
        out["route_top_class_share"] = round(top / len(y), 4)
        return out

    gainers = {}
    for video_id in ("BV1v54y147rC", "BV1vq4y1d7Lf", "BV142421c7JZ"):
        gainers[video_id] = video_detail(video_id, "other_16")

    # ---- 5. 选择噪声：同一留出集上扫过的配置 ----
    sweep = json.loads(WEIGHT_SWEEP.read_text(encoding="utf-8"))
    pages = [r["page"] for r in sweep]
    steps = [int(r["steps"].split("/")[0]) for r in sweep]
    selection_noise = {
        "weights_swept": len(sweep),
        "page_accuracy_range": [min(pages), max(pages)],
        "page_accuracy_span_pp": round(max(pages) - min(pages), 4),
        "step_agreement_range": [min(steps), max(steps)],
        "step_agreement_span_steps": max(steps) - min(steps),
        "note": "同一留出集上仅改变融合比例就产生该幅度变化，属选择噪声量级，不是模型能力变化。",
    }
    tiers_report = ROOT / "output/vjepa2-eval-20261102-claude/report.json"
    reuse = {"configs_on_same_heldout": 0}
    if tiers_report.exists():
        tiers = json.loads(tiers_report.read_text(encoding="utf-8"))["tiers"]
        reuse["configs_on_same_heldout"] = len(tiers)
        reuse["tier_names"] = sorted(tiers)
        reuse["pendulum_4_spread_pp"] = round((max(t["pendulum_4"]["accuracy"] for t in tiers.values())
                                               - min(t["pendulum_4"]["accuracy"] for t in tiers.values())) * 100, 4)

    # ---- 6. 步骤级 ----
    route_steps = {row["video"]: row for row in route["step_results"]}
    v3_rows = base_report["v3"]["rows"]
    step_pairs = {}
    for name, row in route_steps.items():
        if name not in v3_rows:
            continue
        base_steps = v3_rows[name]["steps"]
        cand_steps = row["steps"]
        if len(base_steps) != len(cand_steps):
            raise ValueError(f"step count differs {name}")
        if any(a["truth"] != b["truth"] for a, b in zip(base_steps, cand_steps)):
            raise ValueError(f"step truth differs {name}")
        step_pairs[name] = (np.asarray([float(a["detected"] == a["truth"]) for a in base_steps]),
                            np.asarray([float(b["detected"] == b["truth"]) for b in cand_steps]))
    step_base = int(sum(int(p.sum()) for p, _ in step_pairs.values()))
    step_cand = int(sum(int(q.sum()) for _, q in step_pairs.values()))
    step_total = int(sum(len(p) for p, _ in step_pairs.values()))
    rng = np.random.default_rng(SEED)
    names = sorted(step_pairs)
    deltas = []
    for _ in range(REPS):
        pick = rng.integers(0, len(names), len(names))
        b = np.concatenate([step_pairs[names[i]][0] for i in pick])
        c = np.concatenate([step_pairs[names[i]][1] for i in pick])
        deltas.append((c.mean() - b.mean()) * 100)
    deltas = np.asarray(deltas)
    step_analysis = {"videos": len(step_pairs), "steps": step_total,
                     "v3_agree": step_base, "route_agree": step_cand,
                     "v3_accuracy": round(step_base / step_total, 4),
                     "route_accuracy": round(step_cand / step_total, 4),
                     "delta_steps": step_cand - step_base,
                     "delta_ci95_pp": [round(float(np.percentile(deltas, 2.5)), 4),
                                       round(float(np.percentile(deltas, 97.5)), 4)],
                     "delta_p_le_0": round(float((deltas <= 0).mean()), 4),
                     "steps_per_video": {n: len(p) for n, (p, _) in sorted(step_pairs.items())},
                     "single_step_swing_pp": round(100.0 / step_total, 4)}

    # ---- 7. 标签来源 ----
    provenance = {
        "label_kind": "逐窗口动作真值来自 AI 密集标注（见 output/dataset-audit-20261102-claude/REPORT.md：4-7 秒一标、AI 判断、非教师确认）",
        "teacher_gold": False,
        "corrected_labels_applied": False,
        "corrections_note": "output/label-review-20261102-claude/corrections.json 的修正未进入本次比较（冻结 labels_sha256 未变）",
    }

    payload = {
        "frozen_split": {"train": sum(1 for r in frozen.values() if r["split"] == "train"),
                         "heldout": len(tests),
                         "heldout_independent": sum(1 for v in tests if frozen[v["id"]]["independent"] == "yes"),
                         "heldout_flagged": [v["id"] for v in tests if frozen[v["id"]]["independent"] != "yes"]},
        "scopes": {k: {"videos": len(v), "kind": v[1]} for k, v in scopes.items()},
        "reproduce_check": reproduce_check,
        "reproduce": reproduce,
        "cluster_bootstrap": bootstrap,
        "per_video": per_video,
        "effective_units": effective,
        "imbalance": imbalance,
        "temporal_tolerance": tolerance,
        "per_class_recall": per_class,
        "top_gainers": gainers,
        "selection_noise": selection_noise,
        "heldout_reuse": reuse,
        "step_level": step_analysis,
        "label_provenance": provenance,
    }
    (args.output / "caliber.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    print("== reproduce ==")
    for k, v in reproduce_check.items():
        print(f"  {k:22s} recomputed={v['recomputed']:.6f} reported={v['reported']:.6f} match={v['match']}")
    print("== cluster bootstrap (route - v3) ==")
    for k, v in bootstrap.items():
        print(f"  {k:12s} videos={v['videos']:2d} delta={v['delta_mean_pp']:+.3f}pp "
              f"CI={v['delta_ci95_pp']} p(<=0)={v['delta_p_le_0']}")
        pv_ = per_video[k]
        print(f"      better={pv_['videos_better']} worse={pv_['videos_worse']} tied={pv_['videos_tied']} "
              f"windows/run={pv_['windows_per_run']}")
    print("== imbalance ==")
    for k, v in imbalance.items():
        print(f"  {k:12s} top={v['top_class']} {v['top_class_share']:.3f} always-top={v['always_top_class_accuracy']:.3f} "
              f"classes={v['classes_present']} under30={v['classes_under_30_windows']}")
    print("== effective units ==")
    for k, v in effective.items():
        print(f"  {k:12s} videos={v['videos']:2d} windows={v['windows']:6d} truth_runs={v['truth_runs']:4d} "
              f"windows/run={v['windows_per_run']}")
    print("== temporal tolerance ==")
    for k, v in tolerance.items():
        print(f"  {k:12s} {v['mean_accuracy_by_shift']}")
    print("== selection noise ==", selection_noise)
    print("== heldout reuse ==", reuse)
    print("== step level ==", {k: step_analysis[k] for k in
                                ("videos", "steps", "v3_agree", "route_agree", "delta_steps", "delta_ci95_pp", "delta_p_le_0")})


if __name__ == "__main__":
    main()
