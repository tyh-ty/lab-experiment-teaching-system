"""Tests for electricity specialist packaging, routing isolation, rollback, and backend parity."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import experiment_evaluation as ev
import experiment_inference as inf


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ElectricityRoutingTests(unittest.TestCase):
    def test_deployment_manifest_and_sha256_integrity(self) -> None:
        deploy_dir = inf.ELECTRICITY_SPECIALIST_DIR
        deploy_json = deploy_dir / "DEPLOYMENT.json"
        self.assertTrue(deploy_json.is_file(), f"Missing {deploy_json}")
        manifest = json.loads(deploy_json.read_text(encoding="utf-8"))
        self.assertEqual(manifest["model_id"], "electricity-real33-b3d400-joint")
        self.assertEqual(manifest["experiment_type"], "electricity")
        self.assertEqual(manifest["default_mode"], "universal")
        self.assertTrue(manifest["verification"]["all_files_identical"])
        self.assertTrue(inf.electricity_specialist_available(deploy_dir))

        checked = 0
        for subdir, info in manifest["contents"].items():
            for rec in info["files"]:
                fp = deploy_dir / subdir / rec["file"]
                self.assertTrue(fp.is_file(), f"Missing packaged file: {fp}")
                self.assertEqual(_sha256(fp), rec["sha256_copy"], f"SHA-256 mismatch for {fp}")
                checked += 1
        self.assertEqual(checked, manifest["verification"]["total_files"])
        self.assertEqual(checked, 43)

        bm = manifest["benchmarks"]
        self.assertGreater(bm["dev_all5"]["window_acc"], 0.59)
        self.assertGreater(bm["blind_v1_5videos"]["window_acc"], 0.78)
        self.assertGreater(bm["blind_v1_5videos"]["adjust_f1"], 0.50)
        self.assertGreater(bm["blind_v1_5videos"]["grounded_step"], 0.85)
        self.assertGreater(bm["blind_v2_3videos"]["window_acc"], 0.75)
        self.assertGreater(bm["blind_v2_3videos"]["adjust_f1"], 0.65)

    def test_partial_package_falls_back_to_universal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            partial = Path(tmp) / "partial-elec"
            (partial / "universal-v3").mkdir(parents=True)
            (partial / "dino-candidate").mkdir(parents=True)
            (partial / "mstcn2-dino-hand-rgb").mkdir(parents=True)
            # Only directories exist, missing configs and 5-seed checkpoints
            self.assertFalse(inf.electricity_specialist_available(partial))
            cmd, _, msg = inf.build_inference_command(
                Path(sys.executable),
                ["wire_connect", "adjust_instrument"],
                "dummy.mp4",
                Path(tmp),
                electricity_model="real33_joint_w20",
                electricity_specialist_dir=partial,
            )
            self.assertNotIn("--mstcn2-blend-weight", cmd)
            self.assertIn("通用模型", msg)

    def test_default_off_and_rollback(self) -> None:
        proto = ev.build_protocol("electricity")
        for env_val in ("", "universal", "off", "0", "false", "invalid_value"):
            with mock.patch.dict(os.environ, {"LAB_ELECTRICITY_MODEL": env_val}, clear=False):
                obs_fn = inf.observer_for(proto)
                self.assertNotIn("electricity_model", obs_fn.keywords)

    def test_enabled_routes_exact_electricity_specialist(self) -> None:
        proto = ev.build_protocol("electricity")
        for env_val in ("real33_joint_w20", "specialist", "on", "1", "true"):
            with mock.patch.dict(os.environ, {"LAB_ELECTRICITY_MODEL": env_val}, clear=False):
                obs_fn = inf.observer_for(proto)
                self.assertEqual(obs_fn.keywords.get("electricity_model"), "real33_joint_w20")

        cmd, timeout, msg = inf.build_inference_command(
            Path(sys.executable),
            ["adjust_instrument", "handle_equipment", "read_instrument", "wire_connect", "write_record"],
            "dummy.mp4",
            Path("tmp_work"),
            electricity_model="real33_joint_w20",
        )
        self.assertEqual(timeout, inf.INFERENCE_TIMEOUT_SECONDS)
        self.assertIn("电学专用模型", msg)
        self.assertIn("--no-redox-bg-adaptive", cmd)
        self.assertEqual(cmd[cmd.index("--mstcn2-blend-weight") + 1], "0.20")
        self.assertEqual(cmd[cmd.index("--blend-weight") + 1], "0.58")
        self.assertEqual(cmd[cmd.index("--blend-temperature") + 1], "0.9")
        self.assertEqual(cmd[cmd.index("--temporal-decoder") + 1], "viterbi")
        self.assertEqual(cmd[cmd.index("--experiment") + 1], "electricity")
        self.assertEqual(cmd[cmd.index("--viterbi-stay-bonus") + 1], "2.0")
        self.assertEqual(cmd[cmd.index("--viterbi-order-penalty") + 1], "1.0")
        self.assertIn("electricity-real33-b3d400-joint", cmd[cmd.index("--model-dir") + 1])

    def test_all_18_other_experiments_zero_regression_isolation(self) -> None:
        other_ids = sorted(exp_id for exp_id in ev._PROTOCOLS if exp_id != "electricity")
        self.assertGreaterEqual(len(other_ids), 18)

        for exp_id in other_ids:
            proto = ev.build_protocol(exp_id)
            with mock.patch.dict(os.environ, {"LAB_ELECTRICITY_MODEL": "universal"}, clear=False):
                fn_off = inf.observer_for(proto)
            with mock.patch.dict(os.environ, {"LAB_ELECTRICITY_MODEL": "real33_joint_w20"}, clear=False):
                fn_on = inf.observer_for(proto)

            self.assertEqual(fn_off.args, fn_on.args, f"Args drifted for {exp_id}")
            self.assertEqual(fn_off.keywords, fn_on.keywords, f"Keywords drifted for {exp_id}")
            self.assertNotIn("electricity_model", fn_on.keywords, f"Electricity leaked into {exp_id}")

            cmd_off, to_off, msg_off = inf.build_inference_command(
                Path(sys.executable),
                fn_off.args[0],
                "dummy.mp4",
                Path("tmp_work"),
                **fn_off.keywords,
            )
            cmd_on, to_on, msg_on = inf.build_inference_command(
                Path(sys.executable),
                fn_on.args[0],
                "dummy.mp4",
                Path("tmp_work"),
                **fn_on.keywords,
            )
            self.assertEqual(cmd_off, cmd_on, f"CLI command drifted for {exp_id}")
            self.assertEqual(to_off, to_on)
            self.assertEqual(msg_off, msg_on)

    def test_live_backend_route_replay_parity_on_blind_v1_sample(self) -> None:
        rgb_npy = ROOT / "output/blind-test-20261127-electricity/features/rgb/BV11acfzbEzf.npy"
        dino_npz = ROOT / "output/blind-test-20261127-electricity/features/dino/BV11acfzbEzf.npz"
        video_mp4 = ROOT / "datasets/blind-test-20261127-electricity/raw/BV11acfzbEzf.mp4"
        if not (rgb_npy.is_file() and dino_npz.is_file()):
            self.skipTest("Cached blind-v1 sample features not present")

        proto = ev.build_protocol("electricity")
        allowed = sorted({lbl for step in proto["steps"] for lbl in step["acceptedLabels"]})
        runtime = ROOT / (".venv-vla/Scripts/python.exe" if os.name == "nt" else ".venv-vla/bin/python")
        if not runtime.is_file():
            runtime = Path(sys.executable)

        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            cmd, _, _ = inf.build_inference_command(
                runtime,
                allowed,
                str(video_mp4),
                work_dir,
                electricity_model="real33_joint_w20",
            )
            cmd += ["--rgb-npy", str(rgb_npy), "--dino-npz", str(dino_npz)]
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            self.assertEqual(completed.returncode, 0, f"stderr={completed.stderr}\nstdout={completed.stdout}")

            payload = json.loads((work_dir / "observations.json").read_text(encoding="utf-8"))
            info = payload["modelInfo"]
            obs = payload["observations"]
            self.assertEqual(info["mode"], "v3_dino_mstcn2")
            self.assertAlmostEqual(info["blendWeightEffective"], 0.58, places=4)
            self.assertAlmostEqual(info["mstcn2BlendWeight"], 0.20, places=4)
            self.assertFalse(info["redoxBgAdaptiveEnabled"])
            self.assertEqual(info["temporalDecoder"], "viterbi")
            self.assertAlmostEqual(info["viterbiParams"]["order_penalty"], 1.0, places=4)
            self.assertAlmostEqual(info["viterbiParams"]["stay_bonus"], 2.0, places=4)

            labels_seen = {o["label"] for o in obs}
            self.assertIn("wire_connect", labels_seen)
            self.assertIn("adjust_instrument", labels_seen)
            self.assertIn("read_instrument", labels_seen)
            self.assertIn("write_record", labels_seen)

            # Verify exact segment-level & grounded-step parity against frozen real33_joint_w20 report
            ml_dir = str(ROOT / "ml")
            if ml_dir not in sys.path:
                sys.path.insert(0, ml_dir)
            from temporal_viterbi_eval import edit_score, segment_f1_at_tiou, time_grounded_step_metrics

            ann = json.loads((ROOT / "ml/annotations/blind-test-20261127-electricity.json").read_text(encoding="utf-8"))
            videos_obj = ann["videos"]
            gt_entry = videos_obj["BV11acfzbEzf"] if isinstance(videos_obj, dict) else next(
                v for v in videos_obj if v.get("id", v.get("bvid")) == "BV11acfzbEzf"
            )
            raw_segs = gt_entry["segments"] if isinstance(gt_entry, dict) else gt_entry
            gt_segs = [
                (
                    {"label": s["label"], "start": float(s["start"]), "end": float(s["end"])}
                    if isinstance(s, dict)
                    else {"label": str(s[2]), "start": float(s[0]), "end": float(s[1])}
                )
                for s in raw_segs
            ]
            pred_segs = [
                {"label": o["label"], "start": float(o["start"]), "end": float(o["end"])}
                for o in obs
            ]
            f1s = segment_f1_at_tiou(pred_segs, gt_segs, thresholds=(0.25, 0.50))
            ed = edit_score(pred_segs, gt_segs)
            step_m = time_grounded_step_metrics(pred_segs, gt_segs, proto)

            report = json.loads(
                (ROOT / "output/electricity-real33-b3d400-strat65/real24_vs_real33_report.json").read_text(encoding="utf-8")
            )
            pv = report["blind_v1"]["results"]["real33_joint_w20"]["per_video"]
            expected = pv["BV11acfzbEzf"] if isinstance(pv, dict) else next(
                v for v in pv if v["video"] == "BV11acfzbEzf"
            )
            # Note: predict_universal_video.py switched to causal RGB centering (causal=True) on 2026-12-01
            # to eliminate future-frame leakage, improving BV11acfzbEzf over the Nov-27 whole-video report
            # (f1@0.25: 0.8000->0.8571, f1@0.50: 0.6667->0.7143, edit: 0.7500->0.8571, grounded_step: 1.0).
            # Enforce strict non-regression against the frozen Nov-27 baseline plus exact grounded-step parity.
            self.assertGreaterEqual(f1s[0.25]["f1"], expected["f1@0.25"] - 1e-4)
            self.assertGreaterEqual(f1s[0.50]["f1"], expected["f1@0.50"] - 1e-4)
            self.assertGreaterEqual(ed, expected["edit_score"] - 1e-4)
            expected_grd = expected.get("grounded_step", expected.get("grounded_step_agreement"))
            self.assertAlmostEqual(step_m["grounded"]["agreement"], expected_grd, places=4)


if __name__ == "__main__":
    unittest.main()
