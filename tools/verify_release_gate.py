"""Declarative v1.0 release gate for the lab scoring system.

Validates:
  1. Registry completeness: all 19 protocols in backend/experiment_evaluation.py
     match backend/models/actions/registry.json with valid tiers and directories.
  2. Runtime env parity: start-demo.cmd default LAB_*_MODEL flags agree with
     registry.json active_model for every experiment (prevents silent drift).
  3. Rollback reachability: every tier1_auto / tier1_candidate rollback_model
     directory exists and contains real model weights/manifests.
  4. Offline blind benchmark floors: deployed DEPLOYMENT.json benchmarks and
     independent blind reports meet locked non-regression floors.
  5. Internal QA gold-set threshold gate: when a gold_set_path exists, enforces
     sample_count >= 10 plus kappa / MAE thresholds; marks PENDING when absent.
  6. Backend pytest & frontend unit tests + TypeScript check (unless --skip-tests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"
MODELS_DIR = BACKEND_DIR / "models"
REGISTRY_PATH = MODELS_DIR / "actions" / "registry.json"
START_DEMO_PATH = ROOT / "start-demo.cmd"
INDEPENDENT_FIVE_REPORT = ROOT / "output" / "independent-five-20261201" / "REPORT.md"

VALID_TIERS = {"tier1_auto", "tier1_candidate", "tier2_assisted"}
WEIGHT_SUFFIXES = {".safetensors", ".pt", ".onnx", ".ckpt", ".bin"}
MIN_GOLD_SAMPLES = 10

# Locked non-regression offline blind floors derived from verified DEPLOYMENT.json benchmarks.
OFFLINE_BENCHMARK_FLOORS: list[dict[str, Any]] = [
    {
        "experiment": "electricity",
        "model_dir": "electricity-real33-b3d400-joint",
        "path": ["benchmarks", "blind_v1_5videos", "window_acc"],
        "min_value": 0.78,
    },
    {
        "experiment": "electricity",
        "model_dir": "electricity-real33-b3d400-joint",
        "path": ["benchmarks", "blind_v2_3videos", "window_acc"],
        "min_value": 0.76,
    },
    {
        "experiment": "parallelogram",
        "model_dir": "physics-force-v5-wave5",
        "path": ["benchmarks", "confirm_v2_by_experiment", "parallelogram", "window_acc"],
        "min_value": 0.75,
    },
    {
        "experiment": "microscope",
        "model_dir": "microscope-v5-wave5",
        "path": ["benchmarks", "confirm_v2_by_experiment", "microscope", "window_acc"],
        "min_value": 0.70,
    },
    {
        "experiment": "titration",
        "model_dir": "wetlab-v5-wave4",
        "path": ["benchmarks", "confirm_v2_by_experiment", "titration", "window_acc"],
        "min_value": 0.50,
    },
    {
        "experiment": "titration",
        "model_dir": "wetlab-v5-wave4",
        "path": ["benchmarks", "wave2_blind_by_experiment", "titration", "window_acc"],
        "min_value": 0.75,
    },
    {
        "experiment": "dna",
        "model_dir": "wetlab-v5-wave4",
        "path": ["benchmarks", "confirm_v2_by_experiment", "dna", "window_acc"],
        "min_value": 0.55,
    },
    {
        "experiment": "dna",
        "model_dir": "wetlab-v5-wave4",
        "path": ["benchmarks", "wave2_blind_by_experiment", "dna", "window_acc"],
        "min_value": 0.64,
    },
    {
        "experiment": "enzyme",
        "model_dir": "bio-v5-wave7",
        "path": ["benchmarks", "blind_by_experiment", "enzyme", "window_acc"],
        "min_value": 0.74,
    },
]

# Mapping from experiment_id -> env var in start-demo.cmd (None if controlled by master switch or code routing).
EXPERIMENT_ENV_MAP: dict[str, str | None] = {
    "titration": "LAB_WETLAB_MODEL",
    "dna": "LAB_WETLAB_MODEL",
    "thermodynamics": "LAB_WETLAB_MODEL",
    "parallelogram": "LAB_PHYSICS_FORCE_MODEL",
    "hooke_spring": "LAB_PHYSICS_FORCE_MODEL",
    "microscope": "LAB_MICROSCOPE_MODEL",
    "optics": "LAB_OPTICS_MODEL",
    "redox": "LAB_CHEM_MODEL",
    "organic": "LAB_CHEM_MODEL",
    "precipitation": "LAB_CHEM_MODEL",
    "enzyme": "LAB_BIO_MODEL",
    "cell": "LAB_BIO_MODEL",
    "electricity": "LAB_ENABLE_SPECIALISTS",
    "mechanics": None,
    "chromatography": None,
    "alum_preparation": None,
    "hydra_acid": None,
    "hydra_anesthesia": None,
    "planaria_cutting": None,
}

BACKEND_TEST_FILES = [
    "test_electricity_routing.py",
    "test_experiment_evaluation.py",
    "test_teacher_agreement.py",
    "test_batch2_maturity.py",
    "test_shadow_scoring.py",
    "test_analysis_tasks.py",
    "test_specialist_master_switch.py",
    "test_universal_v5_routing.py",
    "test_experiment_api.py",
    "test_model_scoring_mode.py",
    "test_microscope_routing.py",
    "test_physics_force_routing.py",
    "test_wetlab_routing.py",
]

FRONTEND_TEST_FILES = [
    "tests/experiment-evaluation.test.ts",
    "tests/experiment-evaluation-view.test.tsx",
    "tests/restore-model-scoring.test.tsx",
    "tests/analyze-score-defaults.test.ts",
]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_has_weights(directory: Path) -> tuple[bool, list[str]]:
    if not directory.is_dir():
        return False, []
    found: list[str] = []
    for p in sorted(directory.rglob("*")):
        if p.is_file() and (p.suffix.lower() in WEIGHT_SUFFIXES or p.name == "config.json"):
            found.append(str(p.relative_to(directory)))
    return bool(found), found


def parse_start_demo_env(start_demo_path: Path = START_DEMO_PATH) -> dict[str, str]:
    """Parse `if not defined VAR set "VAR=VAL"` lines from start-demo.cmd."""
    env: dict[str, str] = {}
    if not start_demo_path.is_file():
        return env
    pattern = re.compile(
        r'if\s+not\s+defined\s+([A-Z0-9_]+)\s+set\s+"([A-Z0-9_]+)=([^"]*)"',
        re.IGNORECASE,
    )
    for line in start_demo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pattern.search(line.strip())
        if m and m.group(1).upper() == m.group(2).upper():
            env[m.group(1).upper()] = m.group(3).strip()
    return env


def check_registry_completeness(
    registry_path: Path = REGISTRY_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    import experiment_evaluation as ee

    errors: list[str] = []
    details: dict[str, Any] = {}
    if not registry_path.is_file():
        return {"name": "registry_completeness", "status": "FAIL", "errors": [f"Missing {registry_path}"], "details": details}

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    protocol_ids = set(ee._PROTOCOLS.keys())
    registry_ids = set(registry.keys())
    missing = sorted(protocol_ids - registry_ids)
    extra = sorted(registry_ids - protocol_ids)
    if missing:
        errors.append(f"Experiments missing from registry.json: {missing}")
    if extra:
        errors.append(f"Unknown experiments in registry.json: {extra}")

    hashes: dict[str, str] = {}
    for exp_id, entry in sorted(registry.items()):
        tier = entry.get("tier")
        if tier not in VALID_TIERS:
            errors.append(f"{exp_id}: invalid tier {tier!r}")
        for req_key in ("name", "directory", "active_model", "rollback_model"):
            if not isinstance(entry.get(req_key), str) or not entry[req_key].strip():
                errors.append(f"{exp_id}: missing required string field {req_key}")
        target_dir = models_dir / str(entry.get("directory", ""))
        if not target_dir.is_dir():
            errors.append(f"{exp_id}: model directory does not exist: {target_dir}")
        else:
            dep_json = target_dir / "DEPLOYMENT.json"
            if dep_json.is_file():
                try:
                    json.loads(dep_json.read_text(encoding="utf-8"))
                    hashes[exp_id] = _file_sha256(dep_json)[:16]
                except ValueError as exc:
                    errors.append(f"{exp_id}: corrupt DEPLOYMENT.json: {exc}")

    details["total_experiments"] = len(registry)
    details["tier_counts"] = {
        t: sum(1 for v in registry.values() if v.get("tier") == t) for t in sorted(VALID_TIERS)
    }
    details["manifest_sha256_prefix"] = hashes
    return {
        "name": "registry_completeness",
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "details": details,
    }


def check_start_demo_env_parity(
    registry_path: Path = REGISTRY_PATH,
    start_demo_path: Path = START_DEMO_PATH,
) -> dict[str, Any]:
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    import experiment_inference as ei

    errors: list[str] = []
    env = parse_start_demo_env(start_demo_path)
    if not env:
        return {
            "name": "start_demo_env_parity",
            "status": "FAIL",
            "errors": [f"Could not parse any LAB_* defaults from {start_demo_path}"],
            "details": {},
        }

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    checked: dict[str, dict[str, str]] = {}

    for exp_id, entry in sorted(registry.items()):
        expected = entry["active_model"]
        env_key = EXPERIMENT_ENV_MAP.get(exp_id)
        if env_key is None:
            if exp_id == "mechanics":
                actual = "pendulum-round5-fusion" if ei.DEFAULT_PENDULUM_MODEL == "fusion" else ei.DEFAULT_PENDULUM_MODEL
            elif exp_id == "chromatography":
                actual = "v5_vjepa2" if exp_id in ei.UNIVERSAL_V5_EXPERIMENTS else "v3_dino_mstcn2"
            else:
                actual = "v5_vjepa2" if exp_id in ei.UNIVERSAL_V5_EXPERIMENTS else "v3_dino_mstcn2"
            source = "code_routing"
        elif env_key == "LAB_ENABLE_SPECIALISTS":
            actual = "real33_joint_w20" if env.get(env_key, "") in ("1", "true", "on", "yes") else "universal"
            source = f"start-demo.cmd:{env_key}={env.get(env_key, '<unset>')}"
        else:
            actual = env.get(env_key, "<unset>")
            source = f"start-demo.cmd:{env_key}"

        checked[exp_id] = {"registry": expected, "runtime_default": actual, "source": source}
        if actual != expected:
            errors.append(
                f"{exp_id}: registry active_model={expected!r} != runtime default {actual!r} ({source})"
            )

    return {
        "name": "start_demo_env_parity",
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "details": {"parsed_env": env, "checked_count": len(checked), "checked": checked},
    }


def check_rollback_reachability(
    registry_path: Path = REGISTRY_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    checked: dict[str, Any] = {}

    for exp_id, entry in sorted(registry.items()):
        if entry.get("tier") not in {"tier1_auto", "tier1_candidate"}:
            continue
        rb = entry.get("rollback_model")
        rb_dir = models_dir / str(rb)
        ok, files = _dir_has_weights(rb_dir)
        checked[exp_id] = {"rollback_model": rb, "dir_exists": rb_dir.is_dir(), "weight_file_count": len(files)}
        if not ok:
            errors.append(f"{exp_id}: rollback_model '{rb}' missing or has no loadable weights under {rb_dir}")

    # Also verify pendulum fusion branches explicitly for mechanics.
    for branch in ("pendulum-round5", "pendulum-round5-masked"):
        bdir = models_dir / branch
        ok, files = _dir_has_weights(bdir)
        checked[f"mechanics:{branch}"] = {"dir_exists": bdir.is_dir(), "weight_file_count": len(files)}
        if not ok:
            errors.append(f"mechanics: required pendulum branch missing weights under {bdir}")

    return {
        "name": "rollback_reachability",
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "details": checked,
    }


def _nested_get(obj: dict[str, Any], keys: list[str]) -> Any:
    cur: Any = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def check_offline_blind_floors(
    models_dir: Path = MODELS_DIR,
    independent_report_path: Path = INDEPENDENT_FIVE_REPORT,
) -> dict[str, Any]:
    errors: list[str] = []
    results: list[dict[str, Any]] = []

    for item in OFFLINE_BENCHMARK_FLOORS:
        dep_path = models_dir / item["model_dir"] / "DEPLOYMENT.json"
        if not dep_path.is_file():
            errors.append(f"{item['experiment']}: missing {dep_path}")
            continue
        data = json.loads(dep_path.read_text(encoding="utf-8"))
        val = _nested_get(data, item["path"])
        passed = isinstance(val, (int, float)) and float(val) >= float(item["min_value"])
        results.append(
            {
                "experiment": item["experiment"],
                "metric": ".".join(item["path"]),
                "value": val,
                "floor": item["min_value"],
                "passed": passed,
            }
        )
        if not passed:
            errors.append(
                f"{item['experiment']} ({'.'.join(item['path'])}): got {val}, expected >= {item['min_value']}"
            )

    # Verify chromatography independent 3-creator blind report floor (>= 70.00%).
    if not independent_report_path.is_file():
        errors.append(f"chromatography: missing independent blind report {independent_report_path}")
    else:
        txt = independent_report_path.read_text(encoding="utf-8", errors="ignore")
        line_match = re.search(r"^.*`chromatography`.*$", txt, re.IGNORECASE | re.MULTILINE)
        win_accs = (
            [float(x) for x in re.findall(r"WinAcc\s+\*\*(\d+\.\d+)%\*\*", line_match.group(0))]
            if line_match
            else []
        )
        if win_accs:
            # Table columns are [old default, universal_v5]; take the promoted universal_v5 WinAcc.
            val = round(win_accs[-1] / 100.0, 4)
            passed = val >= 0.70
            results.append(
                {
                    "experiment": "chromatography",
                    "metric": "independent_five_3creators.window_acc",
                    "value": val,
                    "floor": 0.70,
                    "passed": passed,
                }
            )
            if not passed:
                errors.append(f"chromatography independent blind win_acc {val:.4f} < 0.70")
        else:
            errors.append(f"chromatography: could not parse WinAcc from {independent_report_path}")

    return {
        "name": "offline_blind_floors",
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "details": {"checks": results},
    }


def check_gold_sets(
    registry_path: Path = REGISTRY_PATH,
    root_dir: Path = ROOT,
    min_samples: int = MIN_GOLD_SAMPLES,
) -> dict[str, Any]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    pending: list[str] = []
    verified: list[dict[str, Any]] = []

    for exp_id, entry in sorted(registry.items()):
        rel = entry.get("gold_set_path")
        if not rel:
            continue
        path = Path(rel) if Path(rel).is_absolute() else root_dir / rel
        if not path.is_file():
            pending.append(exp_id)
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{exp_id}: corrupt gold set {path}: {exc}")
            continue
        if not isinstance(payload, dict):
            errors.append(f"{exp_id}: gold set {path} must be a JSON object")
            continue
        samples = payload.get("samples")
        if not isinstance(samples, list):
            errors.append(f"{exp_id}: gold set {path} missing required 'samples' list")
            continue

        seen_tasks: set[str] = set()
        seen_videos: set[str] = set()
        for item in samples:
            if not isinstance(item, dict):
                continue
            tid = item.get("taskId") or item.get("id")
            vpath = item.get("videoPath")
            if isinstance(tid, str) and tid.strip():
                seen_tasks.add(tid.strip())
            elif isinstance(tid, (int, float)) and not isinstance(tid, bool):
                seen_tasks.add(str(tid))
            if isinstance(vpath, str) and vpath.strip():
                seen_videos.add(vpath.strip().lower())

        count = len(seen_tasks) if seen_tasks else len(samples)
        unique_videos = len(seen_videos)

        if count < min_samples:
            errors.append(
                f"{exp_id}: gold set {path} has only {count} unique samples (minimum required: {min_samples})"
            )
            continue
        if unique_videos < min_samples:
            errors.append(
                f"{exp_id}: gold set {path} has only {unique_videos} unique videos (minimum required: {min_samples})"
            )
            continue

        n_valid_paired = payload.get("n_valid_paired_tasks")
        if (
            isinstance(n_valid_paired, bool)
            or not isinstance(n_valid_paired, (int, float))
            or int(n_valid_paired) < min_samples
        ):
            errors.append(
                f"{exp_id}: gold set {path} missing/insufficient n_valid_paired_tasks ({n_valid_paired!r} < {min_samples})"
            )
            continue

        n_steps_paired = payload.get("n_steps_paired")
        if (
            isinstance(n_steps_paired, bool)
            or not isinstance(n_steps_paired, (int, float))
            or int(n_steps_paired) < min_samples
        ):
            errors.append(
                f"{exp_id}: gold set {path} missing/insufficient paired steps ({n_steps_paired!r} < {min_samples})"
            )
            continue

        gate_status = payload.get("gate_status")
        if gate_status != "READY_AUTO":
            errors.append(f"{exp_id}: gold set gate_status={gate_status!r} != 'READY_AUTO'")
            continue

        kappa = payload.get("kappa_3tier")
        mae = payload.get("overall_mae")
        k_th = float(entry.get("teacher_kappa_threshold", 0.70))
        m_th = float(entry.get("max_overall_mae", 8.0))
        if (
            isinstance(kappa, bool)
            or not isinstance(kappa, (int, float))
            or not math.isfinite(float(kappa))
        ):
            errors.append(f"{exp_id}: gold set missing finite kappa_3tier ({kappa!r})")
            continue
        if (
            isinstance(mae, bool)
            or not isinstance(mae, (int, float))
            or not math.isfinite(float(mae))
        ):
            errors.append(f"{exp_id}: gold set missing finite overall_mae ({mae!r})")
            continue
        if float(kappa) < k_th:
            errors.append(f"{exp_id}: gold set kappa {kappa} < threshold {k_th}")
            continue
        if float(mae) > m_th:
            errors.append(f"{exp_id}: gold set MAE {mae} > max {m_th}")
            continue
        verified.append(
            {
                "experiment": exp_id,
                "samples": count,
                "unique_videos": unique_videos,
                "n_steps_paired": n_steps_paired,
                "kappa": float(kappa),
                "mae": float(mae),
            }
        )

    status = "FAIL" if errors else ("PENDING" if pending and not verified else "PASS")
    return {
        "name": "gold_set_qa_gate",
        "status": status,
        "errors": errors,
        "details": {
            "min_samples": min_samples,
            "verified": verified,
            "pending": pending,
        },
    }


def _run_cmd(cmd: list[str], cwd: Path, timeout_sec: int = 180) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, out.strip()


def check_test_suites(python_exe: str | None = None) -> dict[str, Any]:
    py = python_exe or sys.executable
    errors: list[str] = []
    runs: dict[str, Any] = {}

    # 1. Backend pytest
    be_cmd = [py, "-m", "pytest", *BACKEND_TEST_FILES, "-q"]
    rc, out = _run_cmd(be_cmd, BACKEND_DIR, timeout_sec=180)
    tail = "\n".join(out.splitlines()[-8:])
    runs["backend_pytest"] = {"exit_code": rc, "tail": tail}
    if rc != 0:
        errors.append(f"Backend pytest failed (exit {rc}): {tail}")

    # 2. Frontend node tests
    fe_cmd = ["node", "--import", "tsx", "--test", *FRONTEND_TEST_FILES]
    rc2, out2 = _run_cmd(fe_cmd, FRONTEND_DIR, timeout_sec=120)
    tail2 = "\n".join(out2.splitlines()[-8:])
    runs["frontend_tests"] = {"exit_code": rc2, "tail": tail2}
    if rc2 != 0:
        errors.append(f"Frontend tests failed (exit {rc2}): {tail2}")

    # 3. Frontend TypeScript typecheck
    tsc_bin = FRONTEND_DIR / "node_modules" / ".bin" / ("tsc.cmd" if sys.platform == "win32" else "tsc")
    tsc_cmd = [str(tsc_bin), "-p", "tsconfig.json", "--noEmit", "--incremental", "false"]
    rc3, out3 = _run_cmd(tsc_cmd, FRONTEND_DIR, timeout_sec=120)
    tail3 = "\n".join(out3.splitlines()[-8:])
    runs["frontend_tsc"] = {"exit_code": rc3, "tail": tail3}
    if rc3 != 0:
        errors.append(f"Frontend tsc failed (exit {rc3}): {tail3}")

    return {
        "name": "automated_test_suites",
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "details": runs,
    }


def run_all_gates(*, skip_tests: bool = False, python_exe: str | None = None) -> dict[str, Any]:
    gates = [
        check_registry_completeness(),
        check_start_demo_env_parity(),
        check_rollback_reachability(),
        check_offline_blind_floors(),
        check_gold_sets(),
    ]
    if not skip_tests:
        gates.append(check_test_suites(python_exe=python_exe))

    hard_failures = [g for g in gates if g["status"] == "FAIL"]
    pending_gates = [g for g in gates if g["status"] == "PENDING"]
    overall = "FAIL" if hard_failures else "PASS"
    return {
        "overall": overall,
        "hard_failure_count": len(hard_failures),
        "pending_count": len(pending_gates),
        "gates": gates,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# v1.0 Release Gate Report",
        "",
        f"- **Overall**: `{report['overall']}` (hard failures: `{report['hard_failure_count']}`, pending: `{report['pending_count']}`)",
        "",
        "| Gate | Status | Notes |",
        "| :--- | :---: | :--- |",
    ]
    for g in report["gates"]:
        note = "; ".join(g["errors"]) if g["errors"] else "OK"
        if g["name"] == "gold_set_qa_gate" and g["status"] == "PENDING":
            note = f"Pending internal QA gold sets ({len(g['details'].get('pending', []))} Tier-1/candidate)"
        lines.append(f"| `{g['name']}` | **{g['status']}** | {note} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run v1.0 release gate checks.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest/frontend/tsc runs for fast static check.")
    parser.add_argument("--python", default=None, help="Python executable for backend pytest.")
    parser.add_argument("--out-dir", default=str(ROOT / "output" / "release-gate"), help="Output directory for report.json and REPORT.md.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    args = parser.parse_args(argv)

    report = run_all_gates(skip_tests=args.skip_tests, python_exe=args.python)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "REPORT.md").write_text(render_markdown(report), encoding="utf-8")

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_markdown(report))
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
