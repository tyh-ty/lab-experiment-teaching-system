"""Simulated wet-lab / chemistry / biology experiment videos rendered with Blender (EEVEE) for universal v5 training.

Supports all 8 remaining curriculum experiments using procedural glass/liquid/flame/apparatus meshes
and exact MakeHuman MPFB hand trajectories (+X = LEFT hand, -X = RIGHT hand when facing -Y):
  - thermodynamics: weigh -> pour_transfer -> heat -> read_instrument
  - titration:      handle_equipment -> pour_transfer -> drip_titrate -> read_instrument -> write_record
  - dna:            stir_mix -> pour_transfer -> filter -> heat -> observe_result
  - redox:          pour_transfer -> drip_titrate -> observe_result -> write_record
  - organic:        handle_equipment -> pour_transfer -> heat -> observe_result
  - precipitation:  pour_transfer -> drip_titrate -> observe_result -> filter
  - enzyme:         handle_equipment -> drip_titrate -> heat -> observe_result -> write_record
  - cell:           fine_tools -> handle_equipment -> drip_titrate -> microscope_operate -> observe_result
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
from mathutils import Euler, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (HERE, ROOT / "ml"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import blender_electricity_scene as escene  # noqa: E402
import blender_pendulum_scene as pscene  # noqa: E402
import blender_rigid_labs_scene as rscene  # noqa: E402
from blender_pendulum_human import Human  # noqa: E402
from blender_pendulum_motion import Pose, mix, smoothstep  # noqa: E402

FPS = pscene.FPS


def _wet_mats(rng: random.Random) -> tuple[float, tuple[float, float], dict[str, object]]:
    table_h, table_size, mats = rscene._make_base_bench(rng)
    mats["flame"] = escene.emissive_material("m_flame", (1.0, 0.48, 0.08), strength=8.0)
    mats["liquid_clear"] = pscene.material("m_liq_clear", (0.72, 0.86, 0.94), roughness=0.08)
    mats["liquid_pink"] = pscene.material("m_liq_pink", (0.92, 0.42, 0.62), roughness=0.12)
    mats["liquid_purple"] = pscene.material("m_liq_purple", (0.48, 0.12, 0.56), roughness=0.12)
    mats["liquid_amber"] = pscene.material("m_liq_amber", (0.86, 0.62, 0.18), roughness=0.15)
    mats["liquid_blue"] = pscene.material("m_liq_blue", (0.16, 0.48, 0.88), roughness=0.12)
    mats["liquid_white"] = pscene.material("m_liq_white", (0.90, 0.90, 0.88), roughness=0.35)
    mats["liquid_red"] = pscene.material("m_liq_red", (0.82, 0.18, 0.18), roughness=0.18)
    return table_h, table_size, mats


def _add_beaker(name: str, loc: Vector, radius: float, height: float, mats: dict, liq_key: str = "liquid_clear"):
    body = pscene.add_cylinder(f"{name}_glass", radius, height, loc + Vector((0, 0, height / 2)), mats["glass"], vertices=20)
    liq = pscene.add_cylinder(f"{name}_liq", radius * 0.88, height * 0.55, loc + Vector((0, 0, height * 0.30)), mats[liq_key], vertices=18)
    return body, liq


def _add_alcohol_lamp(name: str, loc: Vector, mats: dict):
    pscene.add_cylinder(f"{name}_body", 0.036, 0.055, loc + Vector((0, 0, 0.028)), mats["glass"], vertices=18)
    pscene.add_cylinder(f"{name}_neck", 0.012, 0.018, loc + Vector((0, 0, 0.062)), mats["white"], vertices=12)
    flame = pscene.add_cylinder(f"{name}_flame", 0.008, 0.038, loc + Vector((0, 0, 0.088)), mats["flame"], vertices=12)
    return flame


def _add_test_tube_rack(name: str, loc: Vector, mats: dict, colors: tuple[str, ...]):
    pscene.add_box(f"{name}_base", (0.20, 0.055, 0.014), loc + Vector((0, 0, 0.007)), mats["wood"])
    pscene.add_box(f"{name}_top", (0.20, 0.055, 0.010), loc + Vector((0, 0, 0.095)), mats["wood"])
    for sx in (-0.085, 0.085):
        pscene.add_cylinder(f"{name}_post_{sx}", 0.005, 0.09, loc + Vector((sx, 0, 0.05)), mats["wood"], vertices=10)
    tubes = []
    for i, ckey in enumerate(colors):
        tx = loc.x - 0.06 + i * (0.12 / max(1, len(colors) - 1))
        t_pos = Vector((tx, loc.y, loc.z + 0.085))
        t_obj = pscene.add_cylinder(f"{name}_tube_{i}", 0.010, 0.145, t_pos, mats[ckey], vertices=14)
        tubes.append((t_obj, t_pos))
    return tubes


def _build_plan(seq: list[tuple[str, float]]) -> tuple[list[tuple[str, float, float]], float]:
    plan, cur = [], 0.0
    for lbl, dur in seq:
        plan.append((lbl, cur, cur + dur))
        cur += dur
    return plan, cur


def _step_at(plan: list, t: float) -> tuple[str, float, int]:
    for idx, (s, a, b) in enumerate(plan):
        if a <= t < b or (idx == len(plan) - 1 and t >= a):
            return s, max(0.0, min(1.0, (t - a) / max(b - a, 1e-3))), idx
    return plan[-1][0], 1.0, len(plan) - 1


# =============================================================================
# 1. THERMODYNAMICS (weigh -> pour_transfer -> heat -> read_instrument)
# =============================================================================
class ThermodynamicsLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("water_oil_dual", "calorimeter_single"))
        self.table_h, self.table_size, self.mats = _wet_mats(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        # Electronic balance on operator's left (+X)
        self.scale_pos = Vector((0.20, -0.02, z + 0.018))
        pscene.add_box("e_scale", (0.15, 0.16, 0.032), self.scale_pos, self.mats["white"])
        pscene.add_cylinder("e_scale_pan", 0.052, 0.006, self.scale_pos + Vector((0, 0, 0.020)), self.mats["steel"], vertices=20)

        # Two beakers on heating stands at center (-0.02..+0.04)
        self.b1_pos = Vector((-0.07, -0.02, z + 0.115))
        self.b2_pos = Vector((0.05, -0.02, z + 0.115))
        for tag, bp, lq in (("b1", self.b1_pos, "liquid_clear"), ("b2", self.b2_pos, "liquid_amber")):
            pscene.add_box(f"{tag}_gauze", (0.10, 0.10, 0.006), bp - Vector((0, 0, 0.003)), self.mats["dark_metal"])
            for lx in (-0.042, 0.042):
                for ly in (-0.042, 0.042):
                    pscene.add_cylinder(f"{tag}_leg", 0.004, 0.115, Vector((bp.x + lx, bp.y + ly, z + 0.057)), self.mats["dark_metal"], vertices=8)
            _add_beaker(tag, bp, 0.038, 0.095, self.mats, lq)
            pscene.add_cylinder(f"{tag}_therm", 0.0035, 0.22, bp + Vector((0.01, 0, 0.13)), self.mats["red"], vertices=10)
        self.flame1 = _add_alcohol_lamp("lamp1", Vector((self.b1_pos.x, self.b1_pos.y, z)), self.mats)
        self.flame2 = _add_alcohol_lamp("lamp2", Vector((self.b2_pos.x, self.b2_pos.y, z)), self.mats)

        # Pouring jug on operator's right (-X)
        self.jug_rest = Vector((-0.22, -0.03, z + 0.05))
        self.jug = pscene.add_cylinder("pour_jug", 0.032, 0.10, self.jug_rest, self.mats["liquid_clear"], vertices=16)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("weigh", rng.uniform(5.0, 7.0)),
            ("pour_transfer", rng.uniform(5.0, 7.0)),
            ("heat", rng.uniform(9.0, 12.0)),
            ("read_instrument", rng.uniform(6.0, 8.5)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            wig = Vector((0.007 * math.sin(2.4 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))
            flame_hide = step not in ("heat", "read_instrument")
            pscene.key(self.flame1, frame, hide=flame_hide)
            pscene.key(self.flame2, frame, hide=flame_hide)

            if step == "weigh":
                pscene.key(self.jug, frame, location=self.jug_rest, rotation=Euler((0, 0, 0)))
                left = escene.wrist_for_target(person, self.scale_pos + Vector((0.0, 0.0, 0.055)), hand_len=0.075, z_lift=0.012)
                right = rest_r + Vector((0.04, -0.02, 0.02)) + wig
                grip, gaze, lean = (0.75, 0.25), self.scale_pos + Vector((0, 0, 0.04)), 0.34
            elif step == "pour_transfer":
                u = smoothstep(0.10, 0.45, phase) * (1.0 - smoothstep(0.75, 0.95, phase))
                j_loc = mix(self.jug_rest, self.b1_pos + Vector((-0.05, 0.0, 0.13)), u)
                j_rot = Euler((0.0, math.radians(-52 * u), 0.0))
                pscene.key(self.jug, frame, location=j_loc, rotation=j_rot)
                right = escene.wrist_for_target(person, j_loc + Vector((-0.02, 0.0, 0.02)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, self.b2_pos + Vector((0.05, 0.0, 0.05)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.50, 0.88), self.b1_pos + Vector((0, 0, 0.08)), 0.36
            elif step == "heat":
                pscene.key(self.jug, frame, location=self.jug_rest, rotation=Euler((0, 0, 0)))
                # Stir / adjust lamps gently while heating
                left = self.b2_pos + Vector((0.06, 0.06, 0.12 + 0.02 * math.sin(2.5 * t)))
                right = self.b1_pos + Vector((-0.06, 0.06, 0.12 + 0.02 * math.cos(2.5 * t)))
                grip, gaze, lean = (0.55, 0.55), mix(self.b1_pos, self.b2_pos, 0.5) + Vector((0, 0, 0.05)), 0.38
            else:  # read_instrument
                pscene.key(self.jug, frame, location=self.jug_rest, rotation=Euler((0, 0, 0)))
                scan = 0.5 + 0.5 * math.sin(1.8 * t)
                target = mix(self.b1_pos, self.b2_pos, scan) + Vector((0, 0, 0.18))
                left, right = rest_l + wig * 0.4, rest_r + wig * 0.4
                grip, gaze, lean = (0.15, 0.15), target, 0.46 + 0.03 * math.sin(1.5 * t)
            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)


# =============================================================================
# 2. TITRATION (handle_equipment -> pour_transfer -> drip_titrate -> read_instrument -> write_record)
# =============================================================================
class TitrationLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("acid_burette", "base_burette"))
        self.table_h, self.table_size, self.mats = _wet_mats(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        sx = rng.uniform(0.0, 0.06)
        sy = rng.uniform(-0.05, 0.02)
        # Retort stand + vertical burette
        pscene.add_box("tit_base", (0.18, 0.14, 0.016), (sx, sy, z + 0.008), self.mats["dark_metal"])
        pscene.add_box("tit_white_tile", (0.13, 0.11, 0.004), (sx - 0.02, sy, z + 0.018), self.mats["white"])
        pscene.add_cylinder("tit_rod", 0.006, 0.58, (sx + 0.06, sy + 0.02, z + 0.30), self.mats["steel"], vertices=12)
        pscene.add_box("tit_clamp", (0.11, 0.016, 0.016), (sx + 0.01, sy + 0.02, z + 0.38), self.mats["dark_metal"])
        self.burette_pos = Vector((sx - 0.02, sy, z + 0.36))
        pscene.add_cylinder("burette", 0.007, 0.40, self.burette_pos, self.mats["glass"], vertices=14)
        self.stopcock = Vector((sx - 0.02, sy, z + 0.19))
        pscene.add_box("stopcock", (0.032, 0.010, 0.010), self.stopcock, self.mats["blue"])

        # Conical flask below burette
        self.flask_base = Vector((sx - 0.02, sy, z + 0.022))
        self.flask = pscene.add_cylinder("conical_flask", 0.036, 0.095, self.flask_base + Vector((0, 0, 0.048)), self.mats["liquid_pink"], vertices=18)
        self.jug_rest = Vector((-0.20, -0.04, z + 0.05))
        self.jug = pscene.add_cylinder("reagent_bottle", 0.030, 0.10, self.jug_rest, self.mats["liquid_clear"], vertices=16)
        self.paper_pos, self.pen_rest, self.pen = rscene._make_paper_and_pen(z, -0.28, 0.04, self.mats)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("handle_equipment", rng.uniform(4.5, 6.0)),
            ("pour_transfer", rng.uniform(5.0, 7.0)),
            ("drip_titrate", rng.uniform(10.0, 14.0)),
            ("read_instrument", rng.uniform(4.5, 6.5)),
            ("write_record", rng.uniform(4.5, 6.0)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        steps_f: list[str] = []
        write_start = frames

        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            if step == "write_record" and write_start == frames:
                write_start = frame
            wig = Vector((0.007 * math.sin(2.4 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))
            f_loc = self.flask_base + Vector((0, 0, 0.048))

            if step == "handle_equipment":
                pscene.key(self.jug, frame, location=self.jug_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.flask, frame, location=f_loc)
                left = escene.wrist_for_target(person, self.burette_pos + Vector((0.04, 0.0, 0.02)), hand_len=0.075, z_lift=0.010)
                right = escene.wrist_for_target(person, f_loc + Vector((-0.02, 0.0, 0.03)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.75, 0.75), self.stopcock, 0.32
            elif step == "pour_transfer":
                u = smoothstep(0.10, 0.45, phase) * (1.0 - smoothstep(0.75, 0.95, phase))
                j_loc = mix(self.jug_rest, self.burette_pos + Vector((-0.05, 0.0, 0.22)), u)
                pscene.key(self.jug, frame, location=j_loc, rotation=Euler((0.0, math.radians(-50 * u), 0.0)))
                pscene.key(self.flask, frame, location=f_loc)
                right = escene.wrist_for_target(person, j_loc + Vector((-0.02, 0.0, 0.02)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, self.burette_pos + Vector((0.03, 0.0, 0.14)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.65, 0.88), self.burette_pos + Vector((0, 0, 0.16)), 0.30
            elif step == "drip_titrate":
                pscene.key(self.jug, frame, location=self.jug_rest, rotation=Euler((0, 0, 0)))
                swirl = Vector((0.016 * math.cos(5.5 * t), 0.016 * math.sin(5.5 * t), 0.0))
                pscene.key(self.flask, frame, location=f_loc + swirl)
                # Left hand (+X) controls stopcock, Right hand (-X) swirls conical flask!
                left = escene.wrist_for_target(person, self.stopcock + Vector((0.025, 0.0, 0.0)), hand_len=0.075, z_lift=0.008)
                right = escene.wrist_for_target(person, f_loc + swirl + Vector((-0.025, 0.0, 0.035)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.88, 0.88), f_loc, 0.38
            elif step == "read_instrument":
                pscene.key(self.jug, frame, location=self.jug_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.flask, frame, location=f_loc)
                left = rest_l + wig * 0.3
                right = self.burette_pos + Vector((-0.08, 0.06, 0.04)) + wig * 0.3
                grip, gaze, lean = (0.15, 0.25), self.burette_pos + Vector((0, 0, 0.04)), 0.42
            else:  # write_record
                pscene.key(self.jug, frame, location=self.jug_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.flask, frame, location=f_loc)
                write_pt = self.paper_pos + Vector((0.03 * math.sin(3.4 * t), 0.04 * (0.4 - phase), 0.052))
                left = rest_l + wig * 0.2
                right = write_pt + Vector((0.02, 0.060, 0.048))
                grip, gaze, lean = (0.20, 0.85), write_pt, 0.34

            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
            steps_f.append(step)

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)
            rscene._animate_pen(self.pen, self.pen_rest, self.paper_pos, person, frame, steps_f[frame] == "write_record", write_start)


# =============================================================================
# 3. DNA EXTRACTION (stir_mix -> pour_transfer -> filter -> heat -> observe_result)
# =============================================================================
class DNALab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("onion_lab", "strawberry_lab"))
        self.table_h, self.table_size, self.mats = _wet_mats(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        # Mortar + pestle on +X, filter beaker at center, water bath + test tube on -X
        self.mortar_pos = Vector((0.14, -0.02, z + 0.032))
        pscene.add_cylinder("mortar", 0.055, 0.062, self.mortar_pos, self.mats["white"], vertices=20)
        pscene.add_cylinder("mash", 0.042, 0.024, self.mortar_pos + Vector((0, 0, 0.01)), self.mats["liquid_red"], vertices=16)
        self.pestle_rest = self.mortar_pos + Vector((0.0, 0.0, 0.065))
        self.pestle = pscene.add_cylinder("pestle", 0.011, 0.13, self.pestle_rest, self.mats["white"], vertices=12)

        self.filter_pos = Vector((0.0, -0.02, z))
        _add_beaker("dna_beaker", self.filter_pos, 0.040, 0.095, self.mats, "liquid_white")
        pscene.add_cylinder("dna_funnel", 0.044, 0.055, self.filter_pos + Vector((0, 0, 0.115)), self.mats["white"], vertices=18)

        self.bath_pos = Vector((-0.15, -0.02, z))
        _add_beaker("water_bath", self.bath_pos, 0.048, 0.095, self.mats, "liquid_clear")
        self.tube_rest = self.bath_pos + Vector((0, 0, 0.09))
        self.tube = pscene.add_cylinder("dna_tube", 0.011, 0.14, self.tube_rest, self.mats["liquid_blue"], vertices=14)
        self.bottle_rest = Vector((-0.25, -0.05, z + 0.05))
        self.bottle = pscene.add_cylinder("ethanol_bottle", 0.028, 0.10, self.bottle_rest, self.mats["liquid_clear"], vertices=14)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("stir_mix", rng.uniform(6.0, 8.5)),
            ("pour_transfer", rng.uniform(5.0, 7.0)),
            ("filter", rng.uniform(6.0, 8.5)),
            ("heat", rng.uniform(5.0, 7.0)),
            ("observe_result", rng.uniform(5.0, 7.0)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            wig = Vector((0.007 * math.sin(2.5 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))

            if step == "stir_mix":
                circ = Vector((0.020 * math.cos(6.0 * t), 0.020 * math.sin(6.0 * t), 0.0))
                p_loc = self.pestle_rest + circ
                pscene.key(self.pestle, frame, location=p_loc, rotation=Euler((0.25 * math.sin(6 * t), 0.25 * math.cos(6 * t), 0)))
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.tube, frame, location=self.tube_rest)
                left = escene.wrist_for_target(person, self.mortar_pos + Vector((0.05, 0.0, 0.02)), hand_len=0.075, z_lift=0.010)
                right = escene.wrist_for_target(person, p_loc + Vector((0, 0, 0.04)), hand_len=0.075, z_lift=0.012)
                grip, gaze, lean = (0.80, 0.90), self.mortar_pos, 0.36
            elif step == "pour_transfer":
                u = smoothstep(0.10, 0.45, phase) * (1.0 - smoothstep(0.75, 0.95, phase))
                b_loc = mix(self.bottle_rest, self.filter_pos + Vector((-0.07, 0.0, 0.18)), u)
                pscene.key(self.bottle, frame, location=b_loc, rotation=Euler((0, math.radians(-52 * u), 0)))
                pscene.key(self.pestle, frame, location=self.pestle_rest, rotation=Euler((0.2, 0, 0)))
                pscene.key(self.tube, frame, location=self.tube_rest)
                right = escene.wrist_for_target(person, b_loc + Vector((-0.02, 0, 0.02)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, self.filter_pos + Vector((0.05, 0, 0.06)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.55, 0.88), self.filter_pos + Vector((0, 0, 0.08)), 0.36
            elif step == "filter":
                u = smoothstep(0.10, 0.45, phase) * (1.0 - smoothstep(0.80, 0.95, phase))
                b_loc = mix(self.mortar_pos + Vector((0, 0, 0.04)), self.filter_pos + Vector((0.06, 0, 0.20)), u)
                pscene.key(self.pestle, frame, location=self.pestle_rest, rotation=Euler((0.2, 0, 0)))
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.tube, frame, location=self.tube_rest)
                left = escene.wrist_for_target(person, b_loc, hand_len=0.075, z_lift=0.012)
                right = escene.wrist_for_target(person, self.filter_pos + Vector((-0.05, 0, 0.11)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.85, 0.60), self.filter_pos + Vector((0, 0, 0.11)), 0.38
            elif step == "heat":
                pscene.key(self.pestle, frame, location=self.pestle_rest, rotation=Euler((0.2, 0, 0)))
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.tube, frame, location=self.tube_rest + Vector((0, 0, 0.01 * math.sin(3.0 * t))))
                right = escene.wrist_for_target(person, self.tube_rest + Vector((-0.02, 0, 0.05)), hand_len=0.075, z_lift=0.010)
                left = rest_l + wig * 0.4
                grip, gaze, lean = (0.20, 0.78), self.bath_pos + Vector((0, 0, 0.06)), 0.36
            else:  # observe_result
                u = smoothstep(0.08, 0.35, phase) * (1.0 - smoothstep(0.82, 0.98, phase))
                t_loc = mix(self.tube_rest, Vector((-0.02, 0.02, z + 0.24)), u)
                pscene.key(self.tube, frame, location=t_loc)
                pscene.key(self.pestle, frame, location=self.pestle_rest, rotation=Euler((0.2, 0, 0)))
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                right = escene.wrist_for_target(person, t_loc + Vector((-0.02, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                left = rest_l + wig * 0.3
                grip, gaze, lean = (0.20, 0.85), t_loc, 0.32
            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)


# =============================================================================
# 4. REDOX (pour_transfer -> drip_titrate -> observe_result -> write_record)
# =============================================================================
class RedoxLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("kmno4_tubes", "fe_ki_tubes"))
        self.table_h, self.table_size, self.mats = _wet_mats(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        self.rack_pos = Vector((0.04, -0.02, z))
        self.tubes = _add_test_tube_rack("redox_rack", self.rack_pos, self.mats, ("liquid_purple", "liquid_amber", "liquid_clear"))
        self.bottle_rest = Vector((-0.14, -0.04, z + 0.05))
        self.bottle = pscene.add_cylinder("redox_bottle", 0.026, 0.095, self.bottle_rest, self.mats["liquid_purple"], vertices=14)
        self.dropper_rest = Vector((-0.20, -0.04, z + 0.06))
        self.dropper = pscene.add_cylinder("dropper", 0.005, 0.13, self.dropper_rest, self.mats["red"], vertices=10)
        self.paper_pos, self.pen_rest, self.pen = rscene._make_paper_and_pen(z, -0.28, 0.05, self.mats)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("pour_transfer", rng.uniform(5.5, 7.5)),
            ("drip_titrate", rng.uniform(7.5, 10.5)),
            ("observe_result", rng.uniform(7.0, 9.5)),
            ("write_record", rng.uniform(4.5, 6.5)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        steps_f: list[str] = []
        write_start = frames
        t0_obj, t0_pos = self.tubes[0]

        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            if step == "write_record" and write_start == frames:
                write_start = frame
            wig = Vector((0.007 * math.sin(2.5 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))

            if step == "pour_transfer":
                u = smoothstep(0.10, 0.45, phase) * (1.0 - smoothstep(0.75, 0.95, phase))
                b_loc = mix(self.bottle_rest, t0_pos + Vector((-0.05, 0, 0.10)), u)
                pscene.key(self.bottle, frame, location=b_loc, rotation=Euler((0, math.radians(-50 * u), 0)))
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                pscene.key(t0_obj, frame, location=t0_pos)
                right = escene.wrist_for_target(person, b_loc + Vector((-0.02, 0, 0.02)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, t0_pos + Vector((0.02, 0, 0.03)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.75, 0.88), t0_pos + Vector((0, 0, 0.06)), 0.36
            elif step == "drip_titrate":
                u = smoothstep(0.08, 0.30, phase) * (1.0 - smoothstep(0.82, 0.96, phase))
                d_loc = mix(self.dropper_rest, t0_pos + Vector((0.0, 0.0, 0.12 + 0.012 * math.sin(5.0 * t))), u)
                pscene.key(self.dropper, frame, location=d_loc)
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                pscene.key(t0_obj, frame, location=t0_pos)
                right = escene.wrist_for_target(person, d_loc + Vector((-0.01, 0, 0.03)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, t0_pos + Vector((0.02, 0, 0.03)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.75, 0.90), t0_pos + Vector((0, 0, 0.06)), 0.38
            elif step == "observe_result":
                u = smoothstep(0.08, 0.32, phase) * (1.0 - smoothstep(0.80, 0.96, phase))
                lift = mix(t0_pos, Vector((0.0, 0.02, z + 0.24)), u) + Vector((0.012 * math.sin(4.0 * t), 0, 0))
                pscene.key(t0_obj, frame, location=lift)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                left = escene.wrist_for_target(person, lift + Vector((0.02, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                right = rest_r + wig * 0.3
                grip, gaze, lean = (0.85, 0.20), lift, 0.32
            else:  # write_record
                pscene.key(t0_obj, frame, location=t0_pos)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                write_pt = self.paper_pos + Vector((0.03 * math.sin(3.4 * t), 0.04 * (0.4 - phase), 0.052))
                left, right = rest_l + wig * 0.2, write_pt + Vector((0.02, 0.060, 0.048))
                grip, gaze, lean = (0.20, 0.85), write_pt, 0.34
            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
            steps_f.append(step)

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)
            rscene._animate_pen(self.pen, self.pen_rest, self.paper_pos, person, frame, steps_f[frame] == "write_record", write_start)


# =============================================================================
# 5. ORGANIC (handle_equipment -> pour_transfer -> heat -> observe_result)
# =============================================================================
class OrganicLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("ethyl_acetate_std", "ethyl_acetate_bath"))
        self.table_h, self.table_size, self.mats = _wet_mats(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        # Retort stand + tilted reaction test tube + delivery tube + collecting test tube + alcohol lamp
        pscene.add_box("org_base", (0.18, 0.14, 0.016), (0.08, -0.02, z + 0.008), self.mats["dark_metal"])
        pscene.add_cylinder("org_rod", 0.006, 0.44, (0.14, 0.0, z + 0.23), self.mats["steel"], vertices=12)
        self.react_pos = Vector((0.06, -0.02, z + 0.19))
        rt = pscene.add_cylinder("react_tube", 0.015, 0.17, self.react_pos, self.mats["liquid_clear"], vertices=16)
        rt.rotation_euler = Euler((0.0, math.radians(-38), 0.0))
        self.flame = _add_alcohol_lamp("org_lamp", Vector((0.09, -0.02, z)), self.mats)

        # Delivery tube from reaction tube to collecting tube on -X
        self.collect_pos = Vector((-0.10, -0.02, z + 0.085))
        pscene.add_box("org_rack", (0.08, 0.06, 0.014), (-0.10, -0.02, z + 0.007), self.mats["wood"])
        self.collect_tube = pscene.add_cylinder("collect_tube", 0.014, 0.15, self.collect_pos, self.mats["liquid_amber"], vertices=16)
        self.deliv = rscene._make_curve_segment("delivery_tube", self.mats["glass"], radius=0.004)
        self.bottle_rest = Vector((-0.23, -0.04, z + 0.05))
        self.bottle = pscene.add_cylinder("acid_bottle", 0.028, 0.10, self.bottle_rest, self.mats["liquid_clear"], vertices=14)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("handle_equipment", rng.uniform(5.0, 7.0)),
            ("pour_transfer", rng.uniform(6.0, 8.5)),
            ("heat", rng.uniform(9.0, 12.0)),
            ("observe_result", rng.uniform(5.5, 7.5)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            wig = Vector((0.007 * math.sin(2.4 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))
            pscene.key(self.flame, frame, hide=(step != "heat"))
            rscene._key_curve_segment(self.deliv, frame, self.react_pos + Vector((-0.05, 0, 0.06)), self.collect_pos + Vector((0.0, 0, 0.07)))

            if step == "handle_equipment":
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.collect_tube, frame, location=self.collect_pos)
                left = escene.wrist_for_target(person, self.react_pos + Vector((0.04, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                right = escene.wrist_for_target(person, self.collect_pos + Vector((-0.02, 0, 0.04)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.78, 0.78), mix(self.react_pos, self.collect_pos, 0.5), 0.34
            elif step == "pour_transfer":
                u = smoothstep(0.10, 0.45, phase) * (1.0 - smoothstep(0.75, 0.95, phase))
                b_loc = mix(self.bottle_rest, self.react_pos + Vector((-0.07, 0, 0.10)), u)
                pscene.key(self.bottle, frame, location=b_loc, rotation=Euler((0, math.radians(-50 * u), 0)))
                pscene.key(self.collect_tube, frame, location=self.collect_pos)
                right = escene.wrist_for_target(person, b_loc + Vector((-0.02, 0, 0.02)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, self.react_pos + Vector((0.04, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.70, 0.88), self.react_pos, 0.36
            elif step == "heat":
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.collect_tube, frame, location=self.collect_pos)
                left = Vector((0.12, 0.06, z + 0.10)) + wig * 0.5
                right = rest_r + Vector((0.06, -0.02, 0.02)) + wig * 0.4
                grip, gaze, lean = (0.55, 0.25), self.react_pos, 0.38
            else:  # observe_result
                u = smoothstep(0.08, 0.35, phase) * (1.0 - smoothstep(0.80, 0.96, phase))
                c_loc = mix(self.collect_pos, Vector((-0.04, 0.02, z + 0.23)), u)
                pscene.key(self.collect_tube, frame, location=c_loc)
                pscene.key(self.bottle, frame, location=self.bottle_rest, rotation=Euler((0, 0, 0)))
                right = escene.wrist_for_target(person, c_loc + Vector((-0.02, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                left = rest_l + wig * 0.3
                grip, gaze, lean = (0.20, 0.85), c_loc, 0.32
            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)


# =============================================================================
# 6. PRECIPITATION & FILTRATION (pour_transfer -> drip_titrate -> observe_result -> filter)
# =============================================================================
class PrecipitationLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("salt_filtration", "baso4_precip"))
        self.table_h, self.table_size, self.mats = _wet_mats(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        # Filtration retort stand + funnel + lower beaker on +X
        self.filt_xy = Vector((0.06, -0.02, z))
        pscene.add_box("p_base", (0.16, 0.13, 0.016), (0.06, -0.02, z + 0.008), self.mats["dark_metal"])
        pscene.add_cylinder("p_rod", 0.006, 0.42, (0.12, 0.0, z + 0.22), self.mats["steel"], vertices=12)
        _add_beaker("filtrate_bk", self.filt_xy + Vector((-0.02, 0, 0.016)), 0.038, 0.088, self.mats, "liquid_clear")
        self.funnel_pos = self.filt_xy + Vector((-0.02, 0, 0.155))
        pscene.add_cylinder("p_funnel", 0.042, 0.065, self.funnel_pos, self.mats["white"], vertices=18)

        # Reaction beaker + dropper on -X
        self.react_bk_rest = Vector((-0.12, -0.02, z + 0.045))
        self.react_bk = pscene.add_cylinder("precip_beaker", 0.038, 0.090, self.react_bk_rest, self.mats["liquid_white"], vertices=18)
        self.dropper_rest = Vector((-0.22, -0.04, z + 0.06))
        self.dropper = pscene.add_cylinder("p_dropper", 0.005, 0.13, self.dropper_rest, self.mats["blue"], vertices=10)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("pour_transfer", rng.uniform(5.0, 7.0)),
            ("drip_titrate", rng.uniform(5.5, 7.5)),
            ("observe_result", rng.uniform(5.0, 7.0)),
            ("filter", rng.uniform(9.0, 12.5)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            wig = Vector((0.007 * math.sin(2.4 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))

            if step == "pour_transfer":
                pscene.key(self.react_bk, frame, location=self.react_bk_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                right = escene.wrist_for_target(person, self.react_bk_rest + Vector((-0.03, 0, 0.04)), hand_len=0.075, z_lift=0.012)
                left = rest_l + wig * 0.4
                grip, gaze, lean = (0.25, 0.85), self.react_bk_rest, 0.34
            elif step == "drip_titrate":
                u = smoothstep(0.10, 0.35, phase) * (1.0 - smoothstep(0.80, 0.96, phase))
                d_loc = mix(self.dropper_rest, self.react_bk_rest + Vector((0, 0, 0.11 + 0.01 * math.sin(5 * t))), u)
                pscene.key(self.dropper, frame, location=d_loc)
                pscene.key(self.react_bk, frame, location=self.react_bk_rest, rotation=Euler((0, 0, 0)))
                right = escene.wrist_for_target(person, d_loc + Vector((-0.01, 0, 0.03)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, self.react_bk_rest + Vector((0.04, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.55, 0.88), self.react_bk_rest, 0.38
            elif step == "observe_result":
                u = smoothstep(0.08, 0.35, phase) * (1.0 - smoothstep(0.80, 0.96, phase))
                lift = mix(self.react_bk_rest, Vector((-0.06, 0.02, z + 0.19)), u)
                pscene.key(self.react_bk, frame, location=lift, rotation=Euler((0, 0, 0)))
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                right = escene.wrist_for_target(person, lift + Vector((-0.03, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                left = rest_l + wig * 0.3
                grip, gaze, lean = (0.20, 0.85), lift, 0.34
            else:  # filter (pouring from reaction beaker into funnel along glass rod)
                u = smoothstep(0.08, 0.30, phase) * (1.0 - smoothstep(0.85, 0.98, phase))
                p_loc = mix(self.react_bk_rest, self.funnel_pos + Vector((-0.06, 0, 0.09)), u)
                pscene.key(self.react_bk, frame, location=p_loc, rotation=Euler((0, math.radians(-52 * u), 0)))
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                right = escene.wrist_for_target(person, p_loc + Vector((-0.03, 0, 0.02)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, self.funnel_pos + Vector((0.04, 0, 0.04)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.70, 0.90), self.funnel_pos, 0.38
            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)


# =============================================================================
# 7. ENZYME ACTIVITY (handle_equipment -> drip_titrate -> heat -> observe_result -> write_record)
# =============================================================================
class EnzymeLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("amylase_temp", "catalase_temp"))
        self.table_h, self.table_size, self.mats = _wet_mats(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        self.rack_pos = Vector((0.08, -0.02, z))
        self.tubes = _add_test_tube_rack("enz_rack", self.rack_pos, self.mats, ("liquid_blue", "liquid_clear", "liquid_amber"))
        self.bath_pos = Vector((-0.11, -0.02, z))
        _add_beaker("enz_bath", self.bath_pos, 0.050, 0.095, self.mats, "liquid_clear")
        self.dropper_rest = Vector((-0.20, -0.05, z + 0.06))
        self.dropper = pscene.add_cylinder("enz_dropper", 0.005, 0.13, self.dropper_rest, self.mats["yellow"], vertices=10)
        self.paper_pos, self.pen_rest, self.pen = rscene._make_paper_and_pen(z, -0.28, 0.05, self.mats)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("handle_equipment", rng.uniform(4.5, 6.5)),
            ("drip_titrate", rng.uniform(7.5, 10.5)),
            ("heat", rng.uniform(6.0, 8.5)),
            ("observe_result", rng.uniform(5.5, 7.5)),
            ("write_record", rng.uniform(4.5, 6.0)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        steps_f: list[str] = []
        write_start = frames
        t1_obj, t1_pos = self.tubes[1]

        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            if step == "write_record" and write_start == frames:
                write_start = frame
            wig = Vector((0.007 * math.sin(2.5 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))

            if step == "handle_equipment":
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                pscene.key(t1_obj, frame, location=t1_pos)
                left = escene.wrist_for_target(person, self.rack_pos + Vector((0.06, 0, 0.10)), hand_len=0.075, z_lift=0.010)
                right = escene.wrist_for_target(person, self.rack_pos + Vector((-0.06, 0, 0.10)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.75, 0.75), self.rack_pos + Vector((0, 0, 0.08)), 0.34
            elif step == "drip_titrate":
                slot = min(2, int(phase * 3))
                target_t = self.tubes[slot][1]
                d_loc = target_t + Vector((0, 0, 0.11 + 0.012 * math.sin(5.0 * t)))
                pscene.key(self.dropper, frame, location=d_loc)
                pscene.key(t1_obj, frame, location=t1_pos)
                right = escene.wrist_for_target(person, d_loc + Vector((-0.01, 0, 0.03)), hand_len=0.075, z_lift=0.012)
                left = escene.wrist_for_target(person, target_t + Vector((0.03, 0, 0.03)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.65, 0.90), target_t + Vector((0, 0, 0.06)), 0.38
            elif step == "heat":
                u = smoothstep(0.08, 0.35, phase) * (1.0 - smoothstep(0.82, 0.96, phase))
                in_bath = mix(t1_pos, self.bath_pos + Vector((0, 0, 0.095)), u)
                pscene.key(t1_obj, frame, location=in_bath)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                right = escene.wrist_for_target(person, in_bath + Vector((-0.02, 0, 0.04)), hand_len=0.075, z_lift=0.010)
                left = rest_l + wig * 0.3
                grip, gaze, lean = (0.20, 0.80), self.bath_pos + Vector((0, 0, 0.08)), 0.36
            elif step == "observe_result":
                u = smoothstep(0.08, 0.32, phase) * (1.0 - smoothstep(0.82, 0.96, phase))
                lift = mix(t1_pos, Vector((0.0, 0.02, z + 0.24)), u)
                pscene.key(t1_obj, frame, location=lift)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                left = escene.wrist_for_target(person, lift + Vector((0.02, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                right = rest_r + wig * 0.3
                grip, gaze, lean = (0.85, 0.20), lift, 0.32
            else:  # write_record
                pscene.key(t1_obj, frame, location=t1_pos)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                write_pt = self.paper_pos + Vector((0.03 * math.sin(3.4 * t), 0.04 * (0.4 - phase), 0.052))
                left, right = rest_l + wig * 0.2, write_pt + Vector((0.02, 0.060, 0.048))
                grip, gaze, lean = (0.20, 0.85), write_pt, 0.34
            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
            steps_f.append(step)

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)
            rscene._animate_pen(self.pen, self.pen_rest, self.paper_pos, person, frame, steps_f[frame] == "write_record", write_start)


# =============================================================================
# 8. CELL PLASMOLYSIS (fine_tools -> handle_equipment -> drip_titrate -> microscope_operate -> observe_result)
# =============================================================================
class CellPlasmolysisLab(rscene.MicroscopeLab):
    def __init__(self, rng: random.Random) -> None:
        super().__init__(rng)
        self.style = rng.choice(("onion_plasmolysis", "elodea_plasmolysis"))
        z = self.table_h
        # Add purple onion piece, forceps, and sucrose dropper on operator's right (-X)
        self.onion_pos = Vector((self.mic_pos.x - 0.20, self.mic_pos.y - 0.06, z + 0.015))
        pscene.add_sphere("purple_onion", 0.024, self.onion_pos, self.mats["red"])
        self.forceps_rest = Vector((self.mic_pos.x - 0.14, self.mic_pos.y - 0.08, z + 0.010))
        self.forceps = pscene.add_box("forceps", (0.008, 0.11, 0.006), self.forceps_rest, self.mats["steel"])
        self.dropper_rest = Vector((self.mic_pos.x - 0.24, self.mic_pos.y + 0.02, z + 0.06))
        self.dropper = pscene.add_cylinder("sucrose_dropper", 0.005, 0.12, self.dropper_rest, self.mats["blue"], vertices=10)

    def plan_steps(self, rng: random.Random):
        return _build_plan([
            ("fine_tools", rng.uniform(5.5, 7.5)),
            ("handle_equipment", rng.uniform(4.5, 6.0)),
            ("drip_titrate", rng.uniform(5.5, 7.5)),
            ("microscope_operate", rng.uniform(7.5, 10.5)),
            ("observe_result", rng.uniform(6.0, 8.5)),
        ])

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        rest_l, rest_r = Vector((0.24, 0.14, z + 0.09)), Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        slide_on_stage = self.stage_pos + Vector((0.0, 0.0, 0.009))

        for frame in range(frames):
            t = frame / FPS
            step, phase, _ = _step_at(plan, t)
            wig = Vector((0.007 * math.sin(2.5 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))

            if step == "fine_tools":
                u = smoothstep(0.10, 0.85, phase)
                f_loc = mix(self.onion_pos + Vector((0, 0, 0.03)), self.slide_rest + Vector((0, 0, 0.03)), u)
                pscene.key(self.forceps, frame, location=f_loc, rotation=Euler((0.3, 0, 0.4)))
                pscene.key(self.slide, frame, location=self.slide_rest)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                right = escene.wrist_for_target(person, f_loc + Vector((-0.01, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                left = escene.wrist_for_target(person, self.slide_rest + Vector((0.04, 0, 0.02)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.60, 0.88), self.slide_rest, 0.36
            elif step == "handle_equipment":
                u = smoothstep(0.12, 0.85, phase)
                s_loc = mix(self.slide_rest, slide_on_stage, u) + Vector((0, 0, 0.05 * math.sin(math.pi * u)))
                pscene.key(self.slide, frame, location=s_loc)
                pscene.key(self.forceps, frame, location=self.forceps_rest, rotation=Euler((0, 0, 0)))
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                right = escene.wrist_for_target(person, s_loc, hand_len=0.075, z_lift=0.010)
                left = self.mic_pos + Vector((0.08, 0.02, 0.16)) + wig * 0.4
                grip, gaze, lean = (0.65, 0.82), s_loc, 0.32
            elif step == "drip_titrate":
                u = smoothstep(0.10, 0.35, phase) * (1.0 - smoothstep(0.80, 0.96, phase))
                d_loc = mix(self.dropper_rest, slide_on_stage + Vector((-0.02, 0, 0.07 + 0.01 * math.sin(5 * t))), u)
                pscene.key(self.dropper, frame, location=d_loc)
                pscene.key(self.slide, frame, location=slide_on_stage)
                pscene.key(self.forceps, frame, location=self.forceps_rest, rotation=Euler((0, 0, 0)))
                right = escene.wrist_for_target(person, d_loc + Vector((-0.01, 0, 0.03)), hand_len=0.075, z_lift=0.010)
                left = escene.wrist_for_target(person, slide_on_stage + Vector((0.04, 0, 0.01)), hand_len=0.075, z_lift=0.010)
                grip, gaze, lean = (0.60, 0.88), slide_on_stage, 0.38
            elif step == "microscope_operate":
                pscene.key(self.slide, frame, location=slide_on_stage)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                pscene.key(self.forceps, frame, location=self.forceps_rest, rotation=Euler((0, 0, 0)))
                osc = Vector((0.0, 0.006 * math.sin(4.0 * t), 0.008 * math.cos(4.0 * t)))
                left = escene.wrist_for_target(person, self.knob_l + Vector((0.02, 0, 0)) + osc, hand_len=0.075, z_lift=0.006)
                right = escene.wrist_for_target(person, self.knob_r + Vector((-0.02, 0, 0)) - osc, hand_len=0.075, z_lift=0.006)
                grip, gaze, lean = (0.85, 0.85), self.stage_pos, 0.44 + 0.04 * math.sin(1.8 * t)
            else:  # observe_result
                pscene.key(self.slide, frame, location=slide_on_stage)
                pscene.key(self.dropper, frame, location=self.dropper_rest)
                pscene.key(self.forceps, frame, location=self.forceps_rest, rotation=Euler((0, 0, 0)))
                left = escene.wrist_for_target(person, self.stage_pos + Vector((0.06, 0.02, 0.01)), hand_len=0.075, z_lift=0.005)
                right = escene.wrist_for_target(person, self.knob_r + Vector((-0.02, 0, 0)), hand_len=0.075, z_lift=0.005)
                grip, gaze, lean = (0.40, 0.45), self.stage_pos + Vector((0, -0.02, -0.02)), 0.56 + 0.02 * math.sin(1.2 * t)
            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)


WETLAB_CLASSES = {
    "thermodynamics": ThermodynamicsLab,
    "titration": TitrationLab,
    "dna": DNALab,
    "redox": RedoxLab,
    "organic": OrganicLab,
    "precipitation": PrecipitationLab,
    "enzyme": EnzymeLab,
    "cell": CellPlasmolysisLab,
}


def build_scene(exp_id: str, rng: random.Random):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pscene.setup_world(rng)
    pscene.setup_ground(rng)
    pscene.setup_clutter(rng)
    lab = WETLAB_CLASSES[exp_id](rng)
    plan, total = lab.plan_steps(rng)
    frames = int(round(total * FPS))
    person = Human(rng, lab)
    person.place = Vector((rng.uniform(-0.03, 0.03), lab.table_size[1] / 2 + rng.uniform(0.15, 0.20), 0.0))
    person.facing = math.pi + rng.uniform(-0.16, 0.16)
    person.rig.location = person.place
    person.rig.rotation_euler = (0, 0, person.facing - math.pi)
    bpy.context.view_layer.update()
    person._calibrate_poles()
    lab.animate(rng, person, plan, frames)
    cam_type = escene.setup_camera(rng, lab, frames)
    return lab, person, plan, total, frames, cam_type


def make_video(
    exp_id: str,
    index: int,
    root: Path,
    seed: int,
    prefix: str,
    domain_rand_level: str = "standard",
) -> dict:
    t0 = time.perf_counter()
    rng = random.Random(seed * 1000 + index)
    lab, person, plan, total, frames, cam_type = build_scene(exp_id, rng)
    if domain_rand_level == "wide":
        rscene._apply_wide_domain_randomization(rng)
    video_id = f"{prefix}{index:03d}"
    vid_dir = root / video_id
    frames_dir = vid_dir / "frames_5fps"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pscene.setup_render(rng, frames_dir, frames)
    (vid_dir / "hand_boxes.json").write_text(json.dumps(pscene.hand_boxes(person, frames)), encoding="utf-8")
    bpy.ops.render.render(animation=True)
    escene.write_segments_csv(vid_dir / "action_segments.csv", plan, frames)
    info = {
        "id": video_id,
        "experiment": exp_id,
        "style": lab.style,
        "camera": cam_type,
        "domain_rand_level": domain_rand_level,
        "seconds": round(total, 2),
        "frames": frames,
        "fps": FPS,
        "render_elapsed_s": round(time.perf_counter() - t0, 2),
        "segments": [(s, round(a, 2), round(b, 2)) for s, a, b in plan],
    }
    (vid_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=tuple(WETLAB_CLASSES.keys()), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--still", type=float, default=None)
    parser.add_argument("--domain-rand-level", choices=("standard", "wide"), default="standard")
    args = parser.parse_args(argv)

    prefix = args.prefix or f"{args.experiment[:5]}_b3d"
    for index in range(args.start, args.start + args.count):
        if args.still is not None:
            args.root.mkdir(parents=True, exist_ok=True)
            rng = random.Random(args.seed * 1000 + index)
            lab, person, plan, total, frames, cam_type = build_scene(args.experiment, rng)
            if args.domain_rand_level == "wide":
                rscene._apply_wide_domain_randomization(rng)
            pscene.setup_render(rng, args.root, frames)
            frac = max(0.0, min(1.0, args.still))
            for step_idx, (step, start, end) in enumerate(plan):
                frame = min(frames - 1, max(0, int((start + (end - start) * frac) * FPS)))
                bpy.context.scene.frame_set(frame)
                bpy.context.scene.render.filepath = str(args.root / f"{args.experiment}_still_{index:03d}_{step_idx}_{step}.jpg")
                bpy.ops.render.render(write_still=True)
            print("PREVIEW", json.dumps({"exp": args.experiment, "index": index, "style": lab.style, "camera": cam_type, "frames": frames}), flush=True)
            continue

        if (args.root / f"{prefix}{index:03d}" / "info.json").exists():
            continue
        info = make_video(args.experiment, index, args.root, args.seed, prefix, domain_rand_level=args.domain_rand_level)
        print("VIDEO", json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
