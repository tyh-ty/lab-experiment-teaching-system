"""第 26 步：收口交接——当前默认状态清点 + 关键数字溯源（只读）。

产物：output/accuracy-caliber-dsh-20261102/final-handoff/state.json
用法：python -m ml.final_handoff_dsh
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

OUT = ROOT / "output/accuracy-caliber-dsh-20261102/final-handoff"
MODEL_CFG = ROOT / "ml/config/action-model-default.json"
POST_CFG = ROOT / "ml/config/postprocess-default.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import blend_defaults
    import postprocess_defaults

    model = blend_defaults.load_defaults()
    post = postprocess_defaults.serve()
    post_cfg = postprocess_defaults.load()

    fusion = load(ROOT / "output/codex_accuracy_prior_20261102/fusion_clean_oof_20261103/report.json")
    scope = fusion["scopes"]["primary_excluding_confirmed_duplicates"]
    clusters = scope["video_cluster_statistics"]

    baseline = load(ROOT / "output/accuracy-caliber-dsh-20261102/default-path-20261103/report.json")
    tier1 = load(ROOT / "output/accuracy-caliber-dsh-20261102/tier1-unseen/tier1-eval.json")["groups"]
    unseen = tier1["tier1_unseen"]
    labelled = sum(v["official"]["windows"] for v in unseen.values())
    correct = sum(round(v["official"]["accuracy"] * v["official"]["windows"]) for v in unseen.values())
    reconcile = load(ROOT / "output/lab-scoring-system-20261103-antigravity/step22_scoring_reconciliation/"
                     "reconciliation_results.json")
    heldout19 = reconcile["heldout19VideosReconciliation"]

    state = {
        "generated_from": "ml/final_handoff_dsh.py（只读汇总）",
        "action_model": {
            "path": str(MODEL_CFG.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha(MODEL_CFG),
            "effective": {"mode": model.mode, "blend_weight": model.blend_weight,
                          "temperature": model.temperature, "redox_bg_adaptive": model.redox_bg_adaptive},
        },
        "postprocess": {
            "path": str(POST_CFG.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha(POST_CFG),
            "served_mode": post_cfg["served_name"],
            "effective": post.as_dict(),
            "scenes_available_not_used": {name: params.as_dict()
                                          for name, params in post_cfg["scenes"].items()},
        },
        "verification_command": "python -m ml.lock_default_baseline_dsh --verify",
        "baseline_expected": {
            "windows": {name: round(value["accuracy"], 6) for name, value in baseline["window_default"].items()},
            "steps_19": {"agree": 61, "steps": 78, "hit": 49, "miss": 13, "false": 4},
            "steps_17": {"agree": 53, "steps": 68, "hit": 41, "miss": 12, "false": 3},
            "pendulum_non_pendulum": "22/30 · 39/48",
        },
        "internal_evidence": {
            "fusion_clean_oof": {
                "source": "output/codex_accuracy_prior_20261102/fusion_clean_oof_20261103/report.json",
                "windows": scope["windows"], "videos": scope["videos"], "content_groups": scope["content_groups"],
                "weight": fusion["weight_effective"],
                "v3": {"accuracy": round(scope["v3"]["accuracy"], 4), "macro_recall": round(scope["v3"]["macro_recall"], 4)},
                "fusion_058": {"accuracy": round(scope["fusion_058"]["accuracy"], 4),
                               "macro_recall": round(scope["fusion_058"]["macro_recall"], 4)},
                "micro_ci95": [round(x, 4) for x in clusters["micro_ci95"]],
                "macro_ci95": [round(x, 4) for x in clusters["macro_ci95"]],
                "permutation_p": clusters["micro_permutation_p"],
                "limitation": clusters["limitation"],
            },
            "repo_reconciliation": {
                "source": "output/repo-reconciliation-dsh-20261103/REPORT.md",
                "six_videos_23_steps": {
                    "repo_original_temporal": heldout19["originalRepoModel_temporalVerified_19"]["agree"],
                    "note": "6 段数值见 REPORT.md；19 段对照见右侧三项",
                },
                "heldout19_temporal": {"repo_original": heldout19["originalRepoModel_temporalVerified_19"]["agree"],
                                       "pure_v3": heldout19["pureV3Model_19"]["agree"],
                                       "fusion_058": heldout19["fused058Model_19"]["agree"]},
            },
            "tier1_unseen_pooled": {"windows": labelled, "correct": correct,
                                    "accuracy": round(correct / labelled, 4),
                                    "note": "已被使用，不再是盲测"},
        },
        "cannot_claim": {
            "heldout22_fusion_vs_v3": {"steps": "59/78 → 61/78（+2）", "mcnemar_p": 0.267,
                                       "dedup_p": 0.388, "windows": "52.83→57.00 等（留出集已反复使用）"},
            "tier1": {"windows": labelled, "delta_pp": 1.82, "extra_windows": 15,
                      "note": "3 段、一段倒退、3 簇置换最小 p=0.25"},
            "no_clean_unseen": "output/unseen_readiness_dsh_20261103/：可用 0 段",
        },
    }
    (OUT / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"action_model": state["action_model"]["effective"],
                      "postprocess": state["postprocess"]["effective"],
                      "hashes": {"model": state["action_model"]["sha256"],
                                 "post": state["postprocess"]["sha256"]},
                      "oof": state["internal_evidence"]["fusion_clean_oof"],
                      "tier1": state["internal_evidence"]["tier1_unseen_pooled"],
                      "repo19": state["internal_evidence"]["repo_reconciliation"]["heldout19_temporal"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
