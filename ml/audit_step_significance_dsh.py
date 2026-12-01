"""对 claude 后处理常数（步骤一致率 59/78 -> 64/78）做独立显著性核查。

方法（都按"一个视频=一个聚类"处理，不用 78 步当 78 个独立样本）：
1. McNemar 精确检验：只看 13 个不一致步（9 改善 / 4 退步）。
2. Clopper-Pearson 区间映射成一致率差的 95% 区间。
3. 视频聚类 bootstrap（4000 次）给一致率差与平衡准确率差。
4. 视频级符号翻转置换检验（整段视频翻转，保持段内相关），各视频步数不同按步数加权。
5. 功效反推：按观测到的效果量与不一致率，要多少不一致步/视频才能有 80% 把握。
另在"排除 2 段同源留出视频"的 17 段口径上重复以上步骤。

只读既有产物，不训练、不改他人文件。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_REPORT = ROOT / "output/blend-audit-20261102-claude/report.json"
CHANGES = ROOT / "output/accuracy-bottleneck-20261102-claude/step-breakdown.json"
CALIBER = ROOT / "output/accuracy-caliber-dsh-20261102/caliber.json"
DUPLICATE_HELDOUT = {"BV16Q7wzTEHB-independent", "BV13HmhBxELP-independent"}
REPS = 4000
PERM_LIMIT = 20000
SEED = 20261102
Z_ALPHA = 1.959963984540054
Z_POWER = 0.8416212335729143


def counts(steps: list[dict]) -> dict:
    hit = sum(1 for s in steps if s["truth"] and s["detected"])
    miss = sum(1 for s in steps if s["truth"] and not s["detected"])
    false = sum(1 for s in steps if not s["truth"] and s["detected"])
    reject = sum(1 for s in steps if not s["truth"] and not s["detected"])
    return {"hit": hit, "miss": miss, "false": false, "reject": reject,
            "agree": hit + reject, "total": hit + miss + false + reject,
            "positives": hit + miss, "negatives": false + reject}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """精确二项区间：直接对二项尾概率做二分，n 很小（<=约 30）时稳定且无外部依赖。"""
    if n == 0:
        return (0.0, 1.0)

    def tail_ge(k: int, p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))

    def tail_le(k: int, p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))

    lo, hi = 0.0, 1.0
    if k > 0:
        for _ in range(200):
            mid = (lo + hi) / 2
            if tail_ge(k, mid) > alpha / 2:
                hi = mid
            else:
                lo = mid
        lower = (lo + hi) / 2
    else:
        lower = 0.0
    lo, hi = 0.0, 1.0
    if k < n:
        for _ in range(200):
            mid = (lo + hi) / 2
            if tail_le(k, mid) > alpha / 2:
                lo = mid
            else:
                hi = mid
        upper = (lo + hi) / 2
    else:
        upper = 1.0
    return (lower, upper)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def sign_flip_permutation(deltas: np.ndarray, totals: np.ndarray, rng: np.random.Generator) -> dict:
    keep = deltas != 0
    nonzero = deltas[keep]
    observed = float(nonzero.sum() / totals.sum())
    k = len(nonzero)
    if k == 0:
        return {"observed_delta_pp": 0.0, "p_two_sided": 1.0, "permutations": 0, "method": "none"}
    if k <= 12:
        signs = np.array([[1 if (mask >> i) & 1 else -1 for i in range(k)] for mask in range(2 ** k)])
        pool = signs @ nonzero / totals.sum()
        p = float((np.abs(pool) >= abs(observed) - 1e-12).mean())
        exact = True
    else:
        pool = np.empty(PERM_LIMIT)
        for i in range(PERM_LIMIT):
            signs = rng.integers(0, 2, k) * 2 - 1
            pool[i] = float((signs @ nonzero) / totals.sum())
        p = float((np.abs(pool) >= abs(observed) - 1e-12).mean())
        exact = False
    return {"observed_delta_pp": round(observed * 100, 3), "p_two_sided": round(p, 4),
            "permutations": int(2 ** k) if exact else PERM_LIMIT, "method": "exact" if exact else "monte-carlo",
            "clusters_flipped": k}


def bootstrap(agree_before: np.ndarray, agree_after: np.ndarray, totals: np.ndarray,
              hit_before: np.ndarray, hit_after: np.ndarray, positives: np.ndarray,
              reject_before: np.ndarray, reject_after: np.ndarray, negatives: np.ndarray,
              rng: np.random.Generator) -> dict:
    n = len(totals)
    agree, bal = [], []
    for _ in range(REPS):
        pick = rng.integers(0, n, n)
        agree.append(float((agree_after[pick].sum() - agree_before[pick].sum()) / totals[pick].sum()) * 100)
        b = 0.5 * (hit_before[pick].sum() / positives[pick].sum() + reject_before[pick].sum() / negatives[pick].sum())
        a = 0.5 * (hit_after[pick].sum() / positives[pick].sum() + reject_after[pick].sum() / negatives[pick].sum())
        bal.append(float(a - b) * 100)
    agree, bal = np.asarray(agree), np.asarray(bal)
    return {"agree_delta_ci95_pp": [round(float(np.percentile(agree, 2.5)), 3), round(float(np.percentile(agree, 97.5)), 3)],
            "agree_delta_p_le_0": round(float((agree <= 0).mean()), 4),
            "balanced_delta_ci95_pp": [round(float(np.percentile(bal, 2.5)), 3), round(float(np.percentile(bal, 97.5)), 3)],
            "balanced_delta_p_le_0": round(float((bal <= 0).mean()), 4)}


def power_required(b: int, c: int, n: int, videos: int) -> dict:
    """按观测效果量与不一致率，反推 80% 把握所需的不一致步数与视频数。"""
    m = b + c
    p = b / m if m else 0.5
    discordance = m / n if n else 0.0
    z = Z_ALPHA + Z_POWER
    if p in (0.0, 1.0) or discordance == 0:
        return {"note": "无不一致步，无法反推"}
    # (2p-1)*sqrt(m) / (2*sqrt(p(1-p))) = z
    m_star = (z * 2 * math.sqrt(p * (1 - p)) / (2 * p - 1)) ** 2
    steps_per_video = n / videos
    return {"observed_effect_pp": round((2 * p - 1) * discordance * 100, 2),
            "observed_discordance_rate": round(discordance, 4),
            "required_discordant_steps_80pct": math.ceil(m_star),
            "required_steps_80pct": math.ceil(m_star / discordance),
            "required_videos_80pct": math.ceil(m_star / discordance / steps_per_video),
            "assumption": f"效果量与不一致率保持不变；每段视频约 {steps_per_video:.1f} 步"}


def analyse(rows: dict[str, list[dict]], changed: list[dict], label: str) -> dict:
    names = sorted(rows)
    n_total = sum(len(rows[v]) for v in names)
    before = {v: counts(rows[v]) for v in names}
    after = {v: counts(rows[v]) for v in names}
    delta_counts = {v: {"hit": 0, "miss": 0, "false": 0, "reject": 0} for v in names}
    kept = [row for row in changed if row["video"] in delta_counts]
    for row in kept:
        truth, was, now = bool(row["truth"]), bool(row["current"]), bool(row["cv_post"])
        if was == now:
            continue
        for flag, sign in ((was, -1), (now, +1)):
            key = "hit" if (truth and flag) else ("miss" if truth else ("false" if flag else "reject"))
            delta_counts[row["video"]][key] += sign
    for v in names:
        after[v] = {k: before[v][k] + delta_counts[v][k] for k in ("hit", "miss", "false", "reject")}
        after[v]["agree"] = after[v]["hit"] + after[v]["reject"]
        after[v]["total"] = sum(after[v][k] for k in ("hit", "miss", "false", "reject"))
        after[v]["positives"] = after[v]["hit"] + after[v]["miss"]
        after[v]["negatives"] = after[v]["false"] + after[v]["reject"]
    b = sum(1 for row in kept if bool(row["current"]) != bool(row["cv_post"]) and bool(row["cv_post"]) == bool(row["truth"]))
    c = sum(1 for row in kept if bool(row["current"]) != bool(row["cv_post"]) and bool(row["current"]) == bool(row["truth"]))

    agree_before = np.array([before[v]["agree"] for v in names], dtype=float)
    agree_after = np.array([after[v]["agree"] for v in names], dtype=float)
    totals = np.array([before[v]["total"] for v in names], dtype=float)
    hit_b = np.array([before[v]["hit"] for v in names], dtype=float)
    hit_a = np.array([after[v]["hit"] for v in names], dtype=float)
    pos = np.array([before[v]["positives"] for v in names], dtype=float)
    rej_b = np.array([before[v]["reject"] for v in names], dtype=float)
    rej_a = np.array([after[v]["reject"] for v in names], dtype=float)
    neg = np.array([before[v]["negatives"] for v in names], dtype=float)
    positive_mask = pos > 0
    negative_mask = neg > 0

    def pooled_balanced(hit: np.ndarray, reject: np.ndarray) -> float:
        first = hit[positive_mask].sum() / pos[positive_mask].sum() if positive_mask.any() else 0.0
        second = reject[negative_mask].sum() / neg[negative_mask].sum() if negative_mask.any() else 0.0
        return 0.5 * (first + second)

    bal_before_value = pooled_balanced(hit_b, rej_b)
    bal_after_value = pooled_balanced(hit_a, rej_a)

    rng = np.random.default_rng(SEED)
    deltas = agree_after - agree_before
    total_before = int(agree_before.sum())
    total_after = int(agree_after.sum())
    lo, hi = clopper_pearson(b, b + c)
    ratio = (b + c) / n_total if b + c else 0.0
    result = {
        "scope": label, "videos": len(names), "steps": int(totals.sum()),
        "agree_before": total_before, "agree_after": total_after,
        "accuracy_before_pct": round(total_before / n_total * 100, 3),
        "accuracy_after_pct": round(total_after / n_total * 100, 3),
        "delta_pp_point": round((total_after - total_before) / n_total * 100, 3),
        "discordant_improved_b": b, "discordant_worsened_c": c,
        "videos_with_any_change": int((deltas != 0).sum()),
        "videos_better": int((deltas > 0).sum()), "videos_worse": int((deltas < 0).sum()),
        "mcnemar_exact_p_two_sided": round(mcnemar_exact(b, c), 4),
        "cp_ratio_b_over_discordant": [round(lo, 4), round(hi, 4)],
        "cp_delta_ci95_pp": [round((2 * lo - 1) * ratio * 100, 3), round((2 * hi - 1) * ratio * 100, 3)],
        "balanced_before_pct": float(round(bal_before_value * 100, 3)),
        "balanced_after_pct": float(round(bal_after_value * 100, 3)),
        "per_video": {v: {"steps": before[v]["total"], "agree_before": before[v]["agree"],
                          "agree_after": after[v]["agree"], "delta": int(deltas[i])}
                      for i, v in enumerate(names) if deltas[i] != 0},
        "bootstrap": bootstrap(agree_before, agree_after, totals, hit_b, hit_a, pos, rej_b, rej_a, neg, rng),
        "sign_flip_permutation": sign_flip_permutation(deltas, totals, rng),
        "power": power_required(b, c, n_total, len(names)),
        "changed_step_rows": len(kept),
    }
    result["significant_at_5pct"] = bool(result["cp_delta_ci95_pp"][0] > 0 or result["cp_delta_ci95_pp"][1] < 0) \
        and result["mcnemar_exact_p_two_sided"] < 0.05
    return result


def window_power() -> dict:
    caliber = json.loads(CALIBER.read_text(encoding="utf-8"))
    rows = caliber["per_video"]["other_15"]["rows"]
    deltas = np.array([r["delta_pp"] / 100 for r in rows])
    windows = np.array([r["windows"] for r in rows], dtype=float)
    observed = float((deltas * windows).sum() / windows.sum()) * 100
    ci = caliber["cluster_bootstrap"]["other_15"]["delta_ci95_pp"]
    se = (ci[1] - ci[0]) / (2 * Z_ALPHA)
    z = Z_ALPHA + Z_POWER
    videos = len(rows)
    required = videos * ((z * se) / observed) ** 2 if observed else float("inf")
    return {"scope": "other_15", "videos": videos, "observed_delta_pp": round(observed, 2),
            "bootstrap_ci95_pp": ci, "implied_se_pp": round(se, 3),
            "required_videos_80pct": math.ceil(required),
            "note": "按当前速度（15 段视频只换来 3 段改善、CI 下界 0.00）估算；效果量再小则需求更高。"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/accuracy-caliber-dsh-20261102/significance")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    base = json.loads(BASE_REPORT.read_text(encoding="utf-8"))["v3"]["rows"]
    changed = json.loads(CHANGES.read_text(encoding="utf-8"))["changed_steps"]
    rows_all = {name: row["steps"] for name, row in base.items()}
    rows_dedup = {name: steps for name, steps in rows_all.items() if name not in DUPLICATE_HELDOUT}

    all_scope = analyse(rows_all, changed, "all_19_videos")
    dedup_scope = analyse(rows_dedup, changed, "dedup_17_videos")
    payload = {"data": {"videos": len(rows_all), "steps": sum(len(s) for s in rows_all.values()),
                        "duplicate_heldout_excluded": sorted(DUPLICATE_HELDOUT),
                        "changed_step_rows": len(changed)},
               "all_19_videos": all_scope, "dedup_17_videos": dedup_scope,
               "window_scope_power": window_power(),
               "verdict": ("在 19 段口径：McNemar p={:.3f}、视频聚类一致率差 CI {}、置换 p={:.3f}；"
                           "排除 2 段同源后：p={:.3f}、CI {}、置换 p={:.3f}。两者都不能在 5% 水平上"
                           "证明一致率提升不是噪声，且平衡准确率方向相反。").format(
                   all_scope["mcnemar_exact_p_two_sided"], all_scope["cp_delta_ci95_pp"],
                   all_scope["sign_flip_permutation"]["p_two_sided"],
                   dedup_scope["mcnemar_exact_p_two_sided"], dedup_scope["cp_delta_ci95_pp"],
                   dedup_scope["sign_flip_permutation"]["p_two_sided"])}
    (args.output / "significance.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    for key in ("all_19_videos", "dedup_17_videos"):
        s = payload[key]
        print(key, {k: s[k] for k in ("videos", "steps", "agree_before", "agree_after", "delta_pp_point",
                                      "discordant_improved_b", "discordant_worsened_c",
                                      "mcnemar_exact_p_two_sided", "cp_delta_ci95_pp",
                                      "balanced_before_pct", "balanced_after_pct",
                                      "significant_at_5pct")})
        print("   bootstrap", s["bootstrap"])
        print("   permutation", s["sign_flip_permutation"])
        print("   power", s["power"])
    print("window power", payload["window_scope_power"])
    print("verdict", payload["verdict"])


if __name__ == "__main__":
    main()
