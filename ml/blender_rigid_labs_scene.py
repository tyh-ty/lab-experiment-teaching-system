"""Simulated rigid-body lab experiment videos rendered with Blender (EEVEE) for universal v5 training.

Supports three rigid-body experiments sharing the MakeHuman MPFB operator & 5 FPS convention
from ml/blender_electricity_scene.py:
  - hooke_spring:  handle_equipment -> hang_weight -> read_instrument -> write_record
  - parallelogram: handle_equipment -> pull_scale -> write_record
  - microscope:    handle_equipment -> microscope_operate -> observe_result -> write_record
"""

from __future__ import annotations

import argparse
import csv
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
from blender_pendulum_human import Human  # noqa: E402
from blender_pendulum_motion import Pose, mix, smoothstep  # noqa: E402

FPS = pscene.FPS


def _make_base_bench(rng: random.Random) -> tuple[float, tuple[float, float], dict[str, object]]:
    table_h = rng.uniform(0.74, 0.80)
    table_size = (rng.uniform(1.12, 1.34), rng.uniform(0.62, 0.74))
    top_colors = (
        ((0.76, 0.77, 0.75), 0.22),
        ((0.22, 0.24, 0.26), 0.28),
        ((0.20, 0.40, 0.30), 0.25),
        ((0.50, 0.34, 0.20), 0.32),
    )
    t_col, t_noise = rng.choice(top_colors)
    top_mat = pscene.material("table_top", t_col, roughness=0.55, noise=t_noise, noise_scale=18.0)
    thick = 0.045
    pscene.add_box("table_top", (*table_size, thick), (0, 0, table_h - thick / 2), top_mat)
    leg_mat = pscene.material("table_legs", (0.18, 0.18, 0.20), roughness=0.45, metallic=0.6)
    for sx in (-1, 1):
        for sy in (-1, 1):
            pscene.add_box(
                "leg",
                (0.045, 0.045, table_h - thick),
                (sx * (table_size[0] / 2 - 0.06), sy * (table_size[1] / 2 - 0.06), (table_h - thick) / 2),
                leg_mat,
            )

    bpy.ops.object.light_add(type="AREA", location=(0.0, -0.10, table_h + 1.45))
    area = bpy.context.active_object
    area.data.energy = rng.uniform(32.0, 48.0)
    area.data.size = 1.3

    mats = {
        "black": pscene.material("m_black", (0.05, 0.05, 0.06), roughness=0.40, metallic=0.15),
        "dark_metal": pscene.material("m_dmetal", (0.15, 0.16, 0.18), roughness=0.35, metallic=0.78),
        "steel": pscene.material("m_steel", (0.76, 0.78, 0.80), roughness=0.22, metallic=0.95),
        "brass": pscene.material("m_brass", (0.82, 0.64, 0.24), roughness=0.25, metallic=0.92),
        "red": pscene.material("m_red", (0.80, 0.10, 0.09), roughness=0.38),
        "blue": pscene.material("m_blue", (0.10, 0.36, 0.76), roughness=0.38),
        "green": pscene.material("m_green", (0.14, 0.54, 0.28), roughness=0.40),
        "yellow": pscene.material("m_yellow", (0.86, 0.66, 0.10), roughness=0.42),
        "wood": pscene.material("m_wood", (0.58, 0.42, 0.24), roughness=0.60, noise=0.30, noise_scale=24.0),
        "white": pscene.material("m_white", (0.84, 0.84, 0.82), roughness=0.68),
        "gray": pscene.material("m_gray", (0.64, 0.66, 0.68), roughness=0.38, metallic=0.35),
        "glass": pscene.material("m_glass", (0.60, 0.80, 0.90), roughness=0.15),
    }
    return table_h, table_size, mats


def _make_paper_and_pen(table_h: float, x: float, y: float, mats: dict[str, object]):
    paper_pos = Vector((x, y, table_h + 0.0015))
    pscene.add_box("notebook_paper", (0.21, 0.16, 0.002), paper_pos, mats["white"])
    pen_rest = paper_pos + Vector((0.08, -0.02, 0.006))
    pen = pscene.add_cylinder("pen", 0.0042, 0.135, pen_rest, mats["blue"], vertices=10)
    return paper_pos, pen_rest, pen


def _animate_pen(
    pen,
    pen_rest: Vector,
    paper_pos: Vector,
    person: Human,
    frame: int,
    writing: bool,
    write_start_frame: int,
) -> None:
    if not writing:
        pscene.key(pen, frame, location=pen_rest, rotation=Euler((math.pi / 2, 0.1, 0.35)))
        return
    bpy.context.scene.frame_set(frame)
    pinch = escene.right_hand_pinch(person)
    pen_z = Vector((0.28, 0.38, 0.88)).normalized()
    held_quat = pen_z.to_track_quat("Z", "Y")
    held_loc = pinch - held_quat.to_matrix() @ Vector((0.0, 0.0, 0.045))
    held_loc.z = max(held_loc.z, paper_pos.z + 0.002)
    w_frames = frame - write_start_frame
    if w_frames < 2:
        u = smoothstep(0.0, 2.0, float(w_frames + 0.5))
        rest_quat = Euler((math.pi / 2, 0.1, 0.35)).to_quaternion()
        pen_loc = mix(pen_rest, held_loc, u)
        pen_rot = rest_quat.slerp(held_quat, u).to_euler()
    else:
        pen_loc = held_loc
        pen_rot = held_quat.to_euler()
    pscene.key(pen, frame, location=pen_loc, rotation=pen_rot)


def _make_curve_segment(name: str, mat, radius: float = 0.0022):
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 6
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    spline = curve.splines.new("POLY")
    spline.points.add(1)
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _key_curve_segment(obj, frame: int, p0: Vector, p1: Vector) -> None:
    pts = obj.data.splines[0].points
    pts[0].co = (p0.x, p0.y, p0.z, 1.0)
    pts[1].co = (p1.x, p1.y, p1.z, 1.0)
    pts[0].keyframe_insert("co", frame=frame)
    pts[1].keyframe_insert("co", frame=frame)


# =============================================================================
# 1. HOOKE'S LAW (hooke_spring)
# =============================================================================
class HookeSpringLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("vertical_retort", "board_scale"))
        self.table_h, self.table_size, self.mats = _make_base_bench(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        sx = rng.uniform(0.02, 0.08)
        sy = rng.uniform(-0.06, 0.02)
        self.stand_xy = Vector((sx, sy, z))

        # Retort stand base, vertical rod (+X side), and top arm extending toward -X
        pscene.add_box("stand_base", (0.18, 0.13, 0.016), (sx, sy, z + 0.008), self.mats["dark_metal"])
        pscene.add_cylinder("stand_rod", 0.006, 0.56, (sx + 0.06, sy + 0.02, z + 0.29), self.mats["steel"], vertices=12)
        self.arm_z = z + 0.52
        pscene.add_box("stand_arm", (0.15, 0.018, 0.016), (sx - 0.01, sy + 0.02, self.arm_z), self.mats["dark_metal"])

        # Vertical ruler beside spring
        self.ruler_pos = Vector((sx - 0.068, sy + 0.02, z + 0.27))
        pscene.add_box("ruler_body", (0.030, 0.006, 0.48), self.ruler_pos, self.mats["yellow"])
        for k in range(10):
            tz = z + 0.08 + k * 0.04
            pscene.add_box(f"tick_{k}", (0.014, 0.007, 0.003), (self.ruler_pos.x + 0.007, self.ruler_pos.y - 0.001, tz), self.mats["black"])

        # Spring anchor & coiled rings
        self.spring_top = Vector((sx - 0.024, sy + 0.02, self.arm_z - 0.01))
        self.n_coils = 12
        self.coils = []
        for i in range(self.n_coils):
            c = pscene.add_cylinder(f"coil_{i}", 0.012, 0.0035, self.spring_top - Vector((0, 0, 0.01 * i)), self.mats["steel"], vertices=14)
            self.coils.append(c)
        self.pointer = pscene.add_box("spring_pointer", (0.040, 0.004, 0.004), self.spring_top - Vector((0.015, 0, 0.14)), self.mats["red"])

        # 4 slotted weights resting on the bench to the operator's right (-X side)
        self.weights = []
        self.weight_rest = []
        for i in range(4):
            w_pos = Vector((sx - 0.17 - i * 0.042, sy - 0.06, z + 0.014))
            w_obj = pscene.add_cylinder(f"weight_{i}", 0.015, 0.026, w_pos, self.mats["brass"] if i % 2 == 0 else self.mats["steel"], vertices=16)
            self.weights.append(w_obj)
            self.weight_rest.append(w_pos)

        self.paper_pos, self.pen_rest, self.pen = _make_paper_and_pen(z, sx - 0.30, sy + 0.04, self.mats)

    def plan_steps(self, rng: random.Random) -> tuple[list[tuple[str, float, float]], float]:
        seq = [
            ("handle_equipment", rng.uniform(4.5, 6.5)),
            ("hang_weight", rng.uniform(7.5, 10.5)),
            ("read_instrument", rng.uniform(5.0, 7.0)),
            ("hang_weight", rng.uniform(6.0, 8.5)),
            ("read_instrument", rng.uniform(4.5, 6.5)),
            ("write_record", rng.uniform(5.0, 7.0)),
        ]
        plan, cur = [], 0.0
        for lbl, dur in seq:
            plan.append((lbl, cur, cur + dur))
            cur += dur
        return plan, cur

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        # Operator faces -Y: LEFT hand is +X, RIGHT hand is -X
        rest_l = Vector((0.24, 0.14, z + 0.09))
        rest_r = Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        step_info: list[tuple[str, float, int]] = []
        write_start = frames

        for frame in range(frames):
            t = frame / FPS
            step, phase, blk = plan[-1][0], 1.0, len(plan) - 1
            for b_idx, (s, a, b) in enumerate(plan):
                if a <= t < b or (b_idx == len(plan) - 1 and t >= a):
                    step, phase, blk = s, max(0.0, min(1.0, (t - a) / max(b - a, 1e-3))), b_idx
                    break
            if step == "write_record" and write_start == frames:
                write_start = frame

            # Determine how many weights are hung (0 -> 2 in first hang block, 2 -> 4 in second)
            if blk == 0:
                n_hung = 0
                active_w = -1
                w_u = 0.0
            elif blk == 1:
                slot = min(1, int(phase * 2))
                w_u = phase * 2 - slot
                n_hung = slot
                active_w = slot
            elif blk == 2:
                n_hung = 2
                active_w = -1
                w_u = 0.0
            elif blk == 3:
                slot = min(1, int(phase * 2))
                w_u = phase * 2 - slot
                n_hung = 2 + slot
                active_w = 2 + slot
            else:
                n_hung = 4
                active_w = -1
                w_u = 0.0

            eff_load = n_hung + (smoothstep(0.65, 0.95, w_u) if active_w >= 0 else 0.0)
            spring_len = 0.11 + 0.042 * eff_load
            hook_pt = self.spring_top - Vector((0.0, 0.0, spring_len))
            for i, coil in enumerate(self.coils):
                frac = (i + 0.5) / self.n_coils
                pscene.key(coil, frame, location=self.spring_top - Vector((0.0, 0.0, frac * spring_len)))
            pscene.key(self.pointer, frame, location=hook_pt + Vector((0.018, 0.0, 0.0)))

            # Keyframe weights
            for i, w_obj in enumerate(self.weights):
                if i < n_hung:
                    pscene.key(w_obj, frame, location=hook_pt - Vector((0.0, 0.0, 0.018 + i * 0.027)))
                elif i == active_w:
                    u = smoothstep(0.10, 0.85, w_u)
                    target = hook_pt - Vector((0.0, 0.0, 0.018 + i * 0.027))
                    arc = mix(self.weight_rest[i], target, u) + Vector((0.0, -0.02, 0.06 * math.sin(math.pi * u)))
                    pscene.key(w_obj, frame, location=arc)
                else:
                    pscene.key(w_obj, frame, location=self.weight_rest[i])

            wig = Vector((0.008 * math.sin(2.5 * t), 0.005 * math.cos(2.0 * t), 0.004 * math.sin(3.0 * t)))
            if step == "handle_equipment":
                left = self.stand_xy + Vector((0.06, 0.03, 0.32)) + wig
                right = self.ruler_pos + Vector((-0.03, 0.04, 0.05 * math.sin(2.0 * t)))
                grip = (0.65, 0.65)
                gaze = self.spring_top - Vector((0, 0, 0.08))
                lean = 0.28
            elif step == "hang_weight":
                u = smoothstep(0.10, 0.85, w_u)
                target = hook_pt - Vector((0.0, 0.0, 0.018 + max(0, active_w) * 0.027))
                arc = mix(self.weight_rest[max(0, active_w)], target, u) + Vector((0.0, -0.02, 0.06 * math.sin(math.pi * u)))
                right = escene.wrist_for_target(person, arc, hand_len=0.075, z_lift=0.005)
                left = self.stand_xy + Vector((0.06, 0.04, 0.28)) + wig * 0.4
                grip = (0.55, 0.88)
                gaze = arc
                lean = min(0.85, max(escene.electricity_reach_lean(person, right, 1), 0.30))
            elif step == "read_instrument":
                read_pt = Vector((self.ruler_pos.x, self.ruler_pos.y, hook_pt.z))
                left = rest_l + Vector((-0.02, 0.0, 0.02)) + wig * 0.3
                right = read_pt + Vector((-0.06, 0.08, 0.0)) + wig * 0.3
                grip = (0.15, 0.25)
                gaze = read_pt
                lean = 0.42 + 0.04 * math.sin(1.4 * t)
            else:  # write_record
                write_pt = self.paper_pos + Vector((0.032 * math.sin(3.4 * t), 0.04 * (0.4 - phase), 0.052))
                left = rest_l + Vector((-0.02, 0.02, 0.0)) + wig * 0.2
                right = write_pt + Vector((0.02, 0.060, 0.048))
                grip = (0.20, 0.85)
                gaze = write_pt
                lean = min(0.70, max(escene.electricity_reach_lean(person, right, 1), 0.30))

            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
            step_info.append((step, phase, blk))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)
            _animate_pen(self.pen, self.pen_rest, self.paper_pos, person, frame, step_info[frame][0] == "write_record", write_start)


# =============================================================================
# 2. PARALLELOGRAM LAW OF FORCES (parallelogram)
# =============================================================================
class ParallelogramLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("flat_board", "tilted_board"))
        self.table_h, self.table_size, self.mats = _make_base_bench(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        bx = rng.uniform(-0.04, 0.04)
        by = rng.uniform(-0.04, 0.02)
        self.board_center = Vector((bx, by, z + 0.012))
        pscene.add_box("wood_board", (0.42, 0.32, 0.018), self.board_center, self.mats["wood"])
        self.paper_pos = Vector((bx, by, z + 0.022))
        pscene.add_box("board_paper", (0.36, 0.26, 0.002), self.paper_pos, self.mats["white"])

        # Top anchor pin (A) and knot target (O)
        self.anchor_a = self.paper_pos + Vector((0.0, 0.10, 0.008))
        self.knot_o = self.paper_pos + Vector((0.0, 0.01, 0.010))
        pscene.add_cylinder("pin_a", 0.006, 0.012, self.anchor_a, self.mats["red"], vertices=12)

        # Rubber band (A -> O) + two dark high-contrast strings (O -> ScaleL(+X), O -> ScaleR(-X))
        self.band = _make_curve_segment("rubber_band", self.mats["yellow"], radius=0.0042)
        self.str_l = _make_curve_segment("string_l", self.mats["black"], radius=0.0025)
        self.str_r = _make_curve_segment("string_r", self.mats["black"], radius=0.0025)

        # Two high-contrast spring dynamometers: LEFT (+X, blue) and RIGHT (-X, red)
        self.scale_l = pscene.add_box("scale_left", (0.032, 0.16, 0.026), self.paper_pos + Vector((0.15, -0.07, 0.024)), self.mats["blue"])
        self.scale_r = pscene.add_box("scale_right", (0.032, 0.16, 0.026), self.paper_pos + Vector((-0.15, -0.07, 0.024)), self.mats["red"])
        self.ruler = pscene.add_box("draw_ruler", (0.22, 0.030, 0.006), self.paper_pos + Vector((0.24, 0.02, 0.006)), self.mats["gray"])
        self.pen_rest = self.paper_pos + Vector((-0.22, -0.02, 0.006))
        self.pen = pscene.add_cylinder("pencil", 0.0045, 0.140, self.pen_rest, self.mats["green"], vertices=10)

    def plan_steps(self, rng: random.Random) -> tuple[list[tuple[str, float, float]], float]:
        seq = [
            ("handle_equipment", rng.uniform(5.0, 7.0)),
            ("pull_scale", rng.uniform(8.5, 11.5)),
            ("write_record", rng.uniform(5.0, 7.0)),
            ("pull_scale", rng.uniform(6.5, 9.0)),
            ("write_record", rng.uniform(5.5, 7.5)),
        ]
        plan, cur = [], 0.0
        for lbl, dur in seq:
            plan.append((lbl, cur, cur + dur))
            cur += dur
        return plan, cur

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        # Operator faces -Y: LEFT hand is +X, RIGHT hand is -X
        rest_l = Vector((0.24, 0.14, z + 0.09))
        rest_r = Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        step_info: list[tuple[str, float, int]] = []
        write_starts: dict[int, int] = {}

        scale_l_rest = self.paper_pos + Vector((0.15, -0.07, 0.024))
        scale_r_rest = self.paper_pos + Vector((-0.15, -0.07, 0.024))
        pull_l_dst = self.knot_o + Vector((0.11, -0.10, 0.022))
        pull_r_dst = self.knot_o + Vector((-0.11, -0.10, 0.022))
        pull_single_dst = self.knot_o + Vector((-0.01, -0.13, 0.022))

        for frame in range(frames):
            t = frame / FPS
            step, phase, blk = plan[-1][0], 1.0, len(plan) - 1
            for b_idx, (s, a, b) in enumerate(plan):
                if a <= t < b or (b_idx == len(plan) - 1 and t >= a):
                    step, phase, blk = s, max(0.0, min(1.0, (t - a) / max(b - a, 1e-3))), b_idx
                    break
            if step == "write_record" and blk not in write_starts:
                write_starts[blk] = frame

            wig = Vector((0.007 * math.sin(2.4 * t), 0.005 * math.cos(2.1 * t), 0.003 * math.sin(2.8 * t)))
            knot_cur = mix(self.anchor_a - Vector((0, 0.03, 0)), self.knot_o, 0.15)
            sl_loc, sr_loc = scale_l_rest, scale_r_rest
            sl_rot, sr_rot = Euler((0, 0, -0.2)), Euler((0, 0, 0.2))

            if step == "handle_equipment":
                u = smoothstep(0.05, 0.90, phase)
                left = mix(self.paper_pos + Vector((0.14, 0.08, 0.03)), self.anchor_a + Vector((0.03, 0.0, 0.03)), u) + wig
                right = mix(self.paper_pos + Vector((-0.14, 0.08, 0.03)), self.anchor_a + Vector((-0.03, 0.0, 0.03)), u) - wig
                grip = (0.65, 0.65)
                gaze = self.anchor_a
                lean = 0.30
            elif step == "pull_scale" and blk == 1:
                u = smoothstep(0.08, 0.35, phase) * (1.0 - smoothstep(0.85, 0.98, phase))
                knot_cur = mix(self.anchor_a - Vector((0, 0.03, 0)), self.knot_o, u)
                sl_loc = mix(scale_l_rest, pull_l_dst, u)
                sr_loc = mix(scale_r_rest, pull_r_dst, u)
                sl_rot = Euler((0, 0, math.radians(38 * u)))
                sr_rot = Euler((0, 0, math.radians(-38 * u)))
                # Hand grasps rear pull-ring so the entire 16cm scale body is clearly visible between knot and hand
                left = escene.wrist_for_target(person, sl_loc + Vector((0.055, -0.075, 0.015)), hand_len=0.075, z_lift=0.015)
                right = escene.wrist_for_target(person, sr_loc + Vector((-0.055, -0.075, 0.015)), hand_len=0.075, z_lift=0.015)
                grip = (0.90, 0.90)
                gaze = knot_cur
                lean = 0.36
            elif step == "pull_scale":  # single-scale resultant pull with RIGHT hand (-X)
                u = smoothstep(0.08, 0.35, phase) * (1.0 - smoothstep(0.85, 0.98, phase))
                knot_cur = mix(self.anchor_a - Vector((0, 0.03, 0)), self.knot_o, u)
                sr_loc = mix(scale_r_rest, pull_single_dst, u)
                sr_rot = Euler((0, 0, 0.0))
                left = rest_l + Vector((-0.04, -0.02, 0.0)) + wig * 0.3
                right = escene.wrist_for_target(person, sr_loc + Vector((0.0, -0.085, 0.015)), hand_len=0.075, z_lift=0.015)
                grip = (0.20, 0.90)
                gaze = knot_cur
                lean = 0.36
            else:  # write_record (marking dots & drawing vectors with RIGHT hand)
                write_pt = self.knot_o + Vector((0.05 * math.sin(3.2 * t), -0.05 * phase, 0.045))
                left = self.paper_pos + Vector((0.10, 0.0, 0.04)) + wig * 0.2
                right = write_pt + Vector((0.02, 0.055, 0.045))
                grip = (0.30, 0.88)
                gaze = write_pt
                lean = 0.34

            pscene.key(self.scale_l, frame, location=sl_loc, rotation=sl_rot)
            pscene.key(self.scale_r, frame, location=sr_loc, rotation=sr_rot)
            _key_curve_segment(self.band, frame, self.anchor_a, knot_cur)
            _key_curve_segment(self.str_l, frame, knot_cur, sl_loc)
            _key_curve_segment(self.str_r, frame, knot_cur, sr_loc)

            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
            step_info.append((step, phase, blk))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)
            s, _, blk = step_info[frame]
            _animate_pen(self.pen, self.pen_rest, self.paper_pos, person, frame, s == "write_record", write_starts.get(blk, frames))


# =============================================================================
# 3. OPTICAL MICROSCOPE (microscope)
# =============================================================================
class MicroscopeLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("monocular_school", "binocular_lab"))
        self.table_h, self.table_size, self.mats = _make_base_bench(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        mx = rng.uniform(-0.06, 0.04)
        my = rng.uniform(-0.04, 0.04)
        self.mic_pos = Vector((mx, my, z))

        # Compound optical microscope geometry
        body_mat = self.mats["white"] if rng.random() < 0.6 else self.mats["black"]
        pscene.add_box("mic_base", (0.14, 0.19, 0.024), (mx, my, z + 0.012), body_mat)
        pscene.add_box("mic_arm", (0.036, 0.042, 0.24), (mx, my - 0.065, z + 0.14), body_mat)
        pscene.add_box("mic_head", (0.048, 0.11, 0.042), (mx, my - 0.02, z + 0.255), body_mat)
        # Black stage + clips
        self.stage_pos = Vector((mx, my + 0.015, z + 0.125))
        pscene.add_box("mic_stage", (0.115, 0.115, 0.010), self.stage_pos, self.mats["black"])
        # Mirror / illuminator below stage
        pscene.add_cylinder("mic_mirror", 0.022, 0.008, (mx, my + 0.015, z + 0.050), self.mats["steel"], vertices=16)
        # Revolving nosepiece + 3 objective lenses
        self.nose_pos = Vector((mx, my + 0.015, z + 0.215))
        pscene.add_cylinder("mic_nosepiece", 0.026, 0.014, self.nose_pos, self.mats["dark_metal"], vertices=16)
        for ang, col in ((0.0, "red"), (2.1, "yellow"), (4.2, "blue")):
            ox = mx + 0.014 * math.cos(ang)
            oy = my + 0.015 + 0.014 * math.sin(ang)
            pscene.add_cylinder(f"obj_{col}", 0.007, 0.036, (ox, oy, z + 0.192), self.mats[col], vertices=12)
        # Inclined eyepiece tube facing operator (+Y)
        self.eyepiece_pos = Vector((mx, my + 0.045, z + 0.315))
        eye_obj = pscene.add_cylinder("mic_eyepiece", 0.013, 0.095, self.eyepiece_pos, self.mats["black"], vertices=14)
        eye_obj.rotation_euler = Euler((math.radians(-28), 0.0, 0.0))
        # Coarse & fine focus knobs on operator's LEFT (+X) and RIGHT (-X) of arm
        self.knob_l = Vector((mx + 0.034, my - 0.055, z + 0.145))
        self.knob_r = Vector((mx - 0.034, my - 0.055, z + 0.145))
        kl = pscene.add_cylinder("knob_l", 0.018, 0.022, self.knob_l, self.mats["dark_metal"], vertices=16)
        kr = pscene.add_cylinder("knob_r", 0.018, 0.022, self.knob_r, self.mats["dark_metal"], vertices=16)
        kl.rotation_euler = Euler((0.0, math.pi / 2, 0.0))
        kr.rotation_euler = Euler((0.0, math.pi / 2, 0.0))

        # Glass slide resting on operator's right (-X) -> placed on stage
        self.slide_rest = Vector((mx - 0.16, my - 0.04, z + 0.005))
        self.slide = pscene.add_box("glass_slide", (0.080, 0.028, 0.005), self.slide_rest, self.mats["glass"])

        self.paper_pos, self.pen_rest, self.pen = _make_paper_and_pen(z, mx - 0.26, my + 0.04, self.mats)

    def plan_steps(self, rng: random.Random) -> tuple[list[tuple[str, float, float]], float]:
        seq = [
            ("handle_equipment", rng.uniform(5.5, 7.5)),
            ("microscope_operate", rng.uniform(10.0, 14.0)),
            ("observe_result", rng.uniform(6.0, 8.5)),
            ("write_record", rng.uniform(5.0, 7.0)),
        ]
        plan, cur = [], 0.0
        for lbl, dur in seq:
            plan.append((lbl, cur, cur + dur))
            cur += dur
        return plan, cur

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        # Operator faces -Y: LEFT hand is +X, RIGHT hand is -X
        rest_l = Vector((0.24, 0.14, z + 0.09))
        rest_r = Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        step_info: list[tuple[str, float]] = []
        write_start = frames

        slide_on_stage = self.stage_pos + Vector((0.0, 0.0, 0.009))
        for frame in range(frames):
            t = frame / FPS
            step, phase = plan[-1][0], 1.0
            for idx, (s, a, b) in enumerate(plan):
                if a <= t < b or (idx == len(plan) - 1 and t >= a):
                    step, phase = s, max(0.0, min(1.0, (t - a) / max(b - a, 1e-3)))
                    break
            if step == "write_record" and write_start == frames:
                write_start = frame

            wig = Vector((0.007 * math.sin(2.6 * t), 0.005 * math.cos(2.1 * t), 0.004 * math.sin(3.2 * t)))
            if step == "handle_equipment":
                u = smoothstep(0.15, 0.85, phase)
                s_loc = mix(self.slide_rest, slide_on_stage, u) + Vector((0.0, 0.0, 0.05 * math.sin(math.pi * u)))
                pscene.key(self.slide, frame, location=s_loc)
                right = escene.wrist_for_target(person, s_loc, hand_len=0.075, z_lift=0.010)
                left = self.mic_pos + Vector((0.08, 0.02, 0.16)) + wig * 0.4
                grip = (0.65, 0.82)
                gaze = s_loc
                lean = 0.30
            elif step == "microscope_operate":
                pscene.key(self.slide, frame, location=slide_on_stage)
                if phase < 0.35:
                    left = escene.wrist_for_target(person, self.nose_pos + Vector((0.03, 0.02, 0.0)), hand_len=0.075, z_lift=0.006)
                    right = escene.wrist_for_target(person, self.knob_r + Vector((-0.02, 0.01, 0.0)), hand_len=0.075, z_lift=0.006)
                else:
                    osc = Vector((0.0, 0.006 * math.sin(4.0 * t), 0.008 * math.cos(4.0 * t)))
                    left = escene.wrist_for_target(person, self.knob_l + Vector((0.02, 0.0, 0.0)) + osc, hand_len=0.075, z_lift=0.006)
                    right = escene.wrist_for_target(person, self.knob_r + Vector((-0.02, 0.0, 0.0)) - osc, hand_len=0.075, z_lift=0.006)
                grip = (0.85, 0.85)
                gaze = self.stage_pos
                lean = 0.44 + 0.04 * math.sin(1.8 * t)
            elif step == "observe_result":
                pscene.key(self.slide, frame, location=slide_on_stage)
                left = escene.wrist_for_target(person, self.stage_pos + Vector((0.06, 0.02, 0.01)), hand_len=0.075, z_lift=0.005)
                right = escene.wrist_for_target(person, self.knob_r + Vector((-0.02, 0.0, 0.0)), hand_len=0.075, z_lift=0.005)
                grip = (0.40, 0.45)
                gaze = self.stage_pos + Vector((0.0, -0.02, -0.02))
                lean = 0.56 + 0.02 * math.sin(1.2 * t)
            else:  # write_record
                pscene.key(self.slide, frame, location=slide_on_stage)
                write_pt = self.paper_pos + Vector((0.032 * math.sin(3.4 * t), 0.04 * (0.4 - phase), 0.052))
                left = rest_l + Vector((-0.02, 0.02, 0.0)) + wig * 0.2
                right = write_pt + Vector((0.02, 0.060, 0.048))
                grip = (0.20, 0.85)
                gaze = write_pt
                lean = min(0.70, max(escene.electricity_reach_lean(person, right, 1), 0.30))

            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
            step_info.append((step, phase))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)
            _animate_pen(self.pen, self.pen_rest, self.paper_pos, person, frame, step_info[frame][0] == "write_record", write_start)


# =============================================================================
# 4. OPTICS GLASS BRICK REFRACTION (optics)
# =============================================================================
class OpticsLab:
    def __init__(self, rng: random.Random) -> None:
        self.style = rng.choice(("wood_board_brick", "cork_board_brick"))
        self.table_h, self.table_size, self.mats = _make_base_bench(rng)
        self.base_xy = (0.0, 0.0)
        z = self.table_h

        bx = rng.uniform(-0.04, 0.04)
        by = rng.uniform(-0.04, 0.02)
        self.board_center = Vector((bx, by, z + 0.012))
        pscene.add_box("opt_board", (0.42, 0.32, 0.018), self.board_center, self.mats["wood"])
        self.paper_pos = Vector((bx, by, z + 0.022))
        pscene.add_box("opt_paper", (0.36, 0.26, 0.002), self.paper_pos, self.mats["white"])

        # Rectangular glass brick (rests off-side -> placed at center -> removed during draw)
        self.brick_rest = self.paper_pos + Vector((0.16, 0.08, 0.018))
        self.brick_center = self.paper_pos + Vector((0.0, 0.0, 0.018))
        self.brick = pscene.add_box("glass_brick", (0.13, 0.068, 0.032), self.brick_rest, self.mats["glass"])

        # 4 optical pins (P1, P2 on incident +Y side; P3, P4 on refracted -Y side)
        self.pin_targets = [
            self.paper_pos + Vector((-0.075, 0.095, 0.020)),
            self.paper_pos + Vector((-0.042, 0.055, 0.020)),
            self.paper_pos + Vector((0.035, -0.055, 0.020)),
            self.paper_pos + Vector((0.068, -0.095, 0.020)),
        ]
        self.pin_rests = [self.paper_pos + Vector((-0.18 - i * 0.016, -0.05, 0.010)) for i in range(4)]
        self.pins = []
        for i in range(4):
            col = "red" if i < 2 else "blue"
            p_obj = pscene.add_cylinder(f"pin_{i}", 0.004, 0.038, self.pin_rests[i], self.mats[col], vertices=12)
            self.pins.append(p_obj)

        # Ruler + protractor + pencil on operator's right (-X)
        self.ruler = pscene.add_box("opt_ruler", (0.24, 0.030, 0.005), self.paper_pos + Vector((0.22, -0.04, 0.005)), self.mats["yellow"])
        self.pen_rest = self.paper_pos + Vector((-0.22, 0.02, 0.006))
        self.pen = pscene.add_cylinder("opt_pencil", 0.0045, 0.140, self.pen_rest, self.mats["green"], vertices=10)

    def plan_steps(self, rng: random.Random) -> tuple[list[tuple[str, float, float]], float]:
        seq = [
            ("handle_equipment", rng.uniform(5.0, 7.0)),
            ("insert_pin", rng.uniform(11.0, 15.0)),
            ("read_instrument", rng.uniform(4.5, 6.5)),
            ("write_record", rng.uniform(6.0, 8.5)),
        ]
        plan, cur = [], 0.0
        for lbl, dur in seq:
            plan.append((lbl, cur, cur + dur))
            cur += dur
        return plan, cur

    def animate(self, rng: random.Random, person: Human, plan: list, frames: int) -> None:
        z = self.table_h
        # Operator faces -Y: LEFT hand is +X, RIGHT hand is -X
        rest_l = Vector((0.24, 0.14, z + 0.09))
        rest_r = Vector((-0.24, 0.14, z + 0.09))
        poses: list[Pose] = []
        step_info: list[tuple[str, float]] = []
        write_start = frames

        for frame in range(frames):
            t = frame / FPS
            step, phase = plan[-1][0], 1.0
            for idx, (s, a, b) in enumerate(plan):
                if a <= t < b or (idx == len(plan) - 1 and t >= a):
                    step, phase = s, max(0.0, min(1.0, (t - a) / max(b - a, 1e-3)))
                    break
            if step == "write_record" and write_start == frames:
                write_start = frame

            wig = Vector((0.006 * math.sin(2.4 * t), 0.005 * math.cos(2.1 * t), 0.003 * math.sin(2.8 * t)))
            if step == "handle_equipment":
                u = smoothstep(0.10, 0.85, phase)
                b_loc = mix(self.brick_rest, self.brick_center, u) + Vector((0.0, 0.0, 0.04 * math.sin(math.pi * u)))
                pscene.key(self.brick, frame, location=b_loc)
                for i, p_obj in enumerate(self.pins):
                    pscene.key(p_obj, frame, location=self.pin_rests[i], rotation=Euler((math.pi / 2, 0.0, 0.2)))
                left = escene.wrist_for_target(person, b_loc + Vector((0.04, 0.0, 0.01)), hand_len=0.075, z_lift=0.012)
                right = escene.wrist_for_target(person, b_loc + Vector((-0.04, 0.0, 0.01)), hand_len=0.075, z_lift=0.012)
                grip = (0.75, 0.75)
                gaze = b_loc
                lean = 0.34
            elif step == "insert_pin":
                pscene.key(self.brick, frame, location=self.brick_center)
                slot = min(3, int(phase * 4))
                local_u = smoothstep(0.08, 0.85, phase * 4 - slot)
                active_pt = self.pin_targets[slot]
                for i, p_obj in enumerate(self.pins):
                    if i < slot:
                        pscene.key(p_obj, frame, location=self.pin_targets[i], rotation=Euler((0.0, 0.0, 0.0)))
                    elif i == slot:
                        p_loc = mix(self.pin_rests[i], self.pin_targets[i], local_u) + Vector((0.0, 0.0, 0.05 * math.sin(math.pi * local_u)))
                        p_rot = Euler((mix(math.pi / 2, 0.0, local_u), 0.0, 0.0))
                        pscene.key(p_obj, frame, location=p_loc, rotation=p_rot)
                        active_pt = p_loc
                    else:
                        pscene.key(p_obj, frame, location=self.pin_rests[i], rotation=Euler((math.pi / 2, 0.0, 0.2)))
                right = escene.wrist_for_target(person, active_pt + Vector((0.0, 0.0, 0.015)), hand_len=0.075, z_lift=0.012)
                left = self.paper_pos + Vector((0.14, 0.05, 0.03)) + wig * 0.4
                grip = (0.30, 0.90)
                gaze = active_pt
                # Lean low when sighting through glass brick for P3/P4
                lean = 0.56 if slot >= 2 else 0.38
            elif step == "read_instrument":
                pscene.key(self.brick, frame, location=self.brick_rest)
                for i, p_obj in enumerate(self.pins):
                    pscene.key(p_obj, frame, location=self.pin_targets[i], rotation=Euler((0.0, 0.0, 0.0)))
                left = self.paper_pos + Vector((0.10, -0.02, 0.04)) + wig * 0.3
                right = self.paper_pos + Vector((-0.08, -0.02, 0.04)) + wig * 0.3
                grip = (0.35, 0.35)
                gaze = self.paper_pos
                lean = 0.46 + 0.03 * math.sin(1.5 * t)
            else:  # write_record (drawing incident/refracted rays & normal)
                pscene.key(self.brick, frame, location=self.brick_rest)
                for i, p_obj in enumerate(self.pins):
                    pscene.key(p_obj, frame, location=self.pin_rests[i], rotation=Euler((math.pi / 2, 0.0, 0.2)))
                write_pt = self.paper_pos + Vector((0.06 * math.sin(3.2 * t), -0.05 * (phase - 0.5), 0.045))
                left = self.paper_pos + Vector((0.10, 0.0, 0.04)) + wig * 0.2
                right = write_pt + Vector((0.02, 0.055, 0.045))
                grip = (0.30, 0.88)
                gaze = write_pt
                lean = 0.36

            poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
            step_info.append((step, phase))

        escene.smooth_poses(poses)
        for frame, pose in enumerate(poses):
            person.key_pose(frame, pose)
            _animate_pen(self.pen, self.pen_rest, self.paper_pos, person, frame, step_info[frame][0] == "write_record", write_start)


LAB_CLASSES = {
    "hooke_spring": HookeSpringLab,
    "parallelogram": ParallelogramLab,
    "microscope": MicroscopeLab,
    "optics": OpticsLab,
}


def build_scene(exp_id: str, rng: random.Random):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pscene.setup_world(rng)
    pscene.setup_ground(rng)
    pscene.setup_clutter(rng)
    lab = LAB_CLASSES[exp_id](rng)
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


def _apply_wide_domain_randomization(rng: random.Random) -> None:
    """Apply extended camera/lighting/exposure perturbations when domain_rand_level='wide'."""
    cam = bpy.context.scene.camera
    if cam is not None:
        cam.location.x += rng.uniform(-0.14, 0.14)
        cam.location.y += rng.uniform(-0.14, 0.14)
        cam.location.z += rng.uniform(-0.10, 0.10)
        if getattr(cam.data, "lens", None) is not None:
            cam.data.lens *= rng.uniform(0.84, 1.18)
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" and obj.data is not None:
            obj.data.energy *= rng.uniform(0.60, 1.45)
            tint = rng.uniform(-0.08, 0.08)
            obj.data.color = (
                max(0.75, min(1.0, 1.0 + tint)),
                max(0.80, min(1.0, 1.0 - abs(tint) * 0.3)),
                max(0.75, min(1.0, 1.0 - tint)),
            )
    vs = bpy.context.scene.view_settings
    if vs is not None:
        vs.exposure = rng.uniform(-0.45, 0.45)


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
        _apply_wide_domain_randomization(rng)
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
    parser.add_argument("--experiment", choices=tuple(LAB_CLASSES.keys()), required=True)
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
                _apply_wide_domain_randomization(rng)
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
