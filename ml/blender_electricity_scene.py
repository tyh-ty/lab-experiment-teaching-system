"""Simulated electricity experiment videos rendered with Blender (EEVEE), for universal action training.

Generates two bench styles (`exam_bench` and `integrated_console`) with an MPFB MakeHuman operator performing
the five sequential actions from ``semantic.ACTIONS``:
  handle_equipment -> wire_connect -> adjust_instrument -> read_instrument -> write_record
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import blender_pendulum_scene as pscene  # noqa: E402
from blender_pendulum_human import Human  # noqa: E402
from blender_pendulum_motion import Pose, mix, smoothstep  # noqa: E402

FPS = pscene.FPS
STEPS = ("handle_equipment", "wire_connect", "adjust_instrument", "read_instrument", "write_record")
DURATIONS = {
    "handle_equipment": (5.0, 7.0),
    "wire_connect": (11.0, 15.0),
    "adjust_instrument": (7.0, 10.0),
    "read_instrument": (6.0, 9.0),
    "write_record": (5.0, 7.0),
}
DIGIT_SEGMENTS = {
    "0": (1, 1, 1, 1, 1, 1, 0),
    "1": (0, 1, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 1, 1, 0, 1),
    "3": (1, 1, 1, 1, 0, 0, 1),
    "4": (0, 1, 1, 0, 0, 1, 1),
    "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (1, 0, 1, 1, 1, 1, 1),
    "7": (1, 1, 1, 0, 0, 0, 0),
    "8": (1, 1, 1, 1, 1, 1, 1),
    "9": (1, 1, 1, 1, 0, 1, 1),
}


def emissive_material(name: str, color, strength: float = 6.0):
    mat = pscene.material(name, color, roughness=0.25)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def make_wire(name: str, mat, radius: float = 0.0028):
    curve = bpy.data.curves.new(name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 10
    curve.bevel_depth = radius
    curve.bevel_resolution = 3
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(2)
    for pt in spline.bezier_points:
        pt.handle_left_type = "FREE"
        pt.handle_right_type = "FREE"
    obj = bpy.data.objects.new(name, curve)
    obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def key_wire(curve_obj, frame: int, p0: Vector, p1: Vector, arch_h: float = 0.045, side_bow: float = 0.02) -> None:
    pts = curve_obj.data.splines[0].bezier_points
    mid = (p0 + p1) * 0.5 + Vector((side_bow, -abs(side_bow) * 0.5, arch_h))
    span = max(0.03, (p1 - p0).length)
    tangent = (p1 - p0).normalized() if (p1 - p0).length > 1e-4 else Vector((1, 0, 0))
    pts[0].co = p0
    pts[0].handle_left = p0 - tangent * (0.12 * span)
    pts[0].handle_right = p0 + tangent * (0.20 * span) + Vector((0, 0, arch_h * 0.55))
    pts[1].co = mid
    pts[1].handle_left = mid - tangent * (0.25 * span)
    pts[1].handle_right = mid + tangent * (0.25 * span)
    pts[2].co = p1
    pts[2].handle_left = p1 - tangent * (0.20 * span) + Vector((0, 0, arch_h * 0.55))
    pts[2].handle_right = p1 + tangent * (0.12 * span)
    for pt in pts:
        pt.keyframe_insert("co", frame=frame)
        pt.keyframe_insert("handle_left", frame=frame)
        pt.keyframe_insert("handle_right", frame=frame)


def add_post(name: str, loc: Vector, mat, parent=None, radius: float = 0.0055, height: float = 0.015) -> Vector:
    pscene.add_cylinder(name, radius, height, loc + Vector((0, 0, height / 2)), mat, vertices=12, parent=parent)
    return loc + Vector((0, 0, height * 0.85))


class ElectricityLab:
    """Randomized electricity laboratory bench supporting Style A (exam bench) and Style B (integrated console)."""

    def __init__(self, rng: random.Random, index: int) -> None:
        self.style = "exam_bench" if index % 2 == 0 else "integrated_console"
        self.table_h = rng.uniform(0.74, 0.80)
        self.table_size = (rng.uniform(1.12, 1.34), rng.uniform(0.62, 0.74))
        self.base_xy = (0.0, 0.0)

        top_colors = (
            ((0.76, 0.77, 0.75), 0.25) if self.style == "exam_bench" else ((0.22, 0.23, 0.25), 0.3),
            ((0.20, 0.40, 0.30), 0.25),
            ((0.48, 0.33, 0.19), 0.35),
            ((0.78, 0.79, 0.78), 0.20),
        )
        t_col, t_noise = rng.choice(top_colors)
        top_mat = pscene.material("table_top", t_col, roughness=0.55, noise=t_noise, noise_scale=18.0)
        thick = 0.045
        pscene.add_box("table_top", (*self.table_size, thick), (0, 0, self.table_h - thick / 2), top_mat)
        leg_mat = pscene.material("table_legs", (0.18, 0.18, 0.20), roughness=0.45, metallic=0.6)
        for sx in (-1, 1):
            for sy in (-1, 1):
                pscene.add_box("leg", (0.045, 0.045, self.table_h - thick),
                               (sx * (self.table_size[0] / 2 - 0.06), sy * (self.table_size[1] / 2 - 0.06),
                                (self.table_h - thick) / 2), leg_mat)

        # Soft overhead lab area light so dials, wires, and hands stay crisp
        bpy.ops.object.light_add(type="AREA", location=(0.0, -0.10, self.table_h + 1.45))
        area = bpy.context.active_object
        area.data.energy = rng.uniform(40.0, 68.0)
        area.data.size = 1.25

        self.mats = {
            "black": pscene.material("m_black", (0.05, 0.05, 0.06), roughness=0.42, metallic=0.15),
            "dark_metal": pscene.material("m_dmetal", (0.14, 0.14, 0.16), roughness=0.35, metallic=0.75),
            "steel": pscene.material("m_steel", (0.76, 0.77, 0.79), roughness=0.22, metallic=0.95),
            "copper": pscene.material("m_copper", (0.85, 0.50, 0.24), roughness=0.25, metallic=0.95),
            "red": pscene.material("m_red", (0.78, 0.08, 0.07), roughness=0.38),
            "wire_black": pscene.material("m_wblack", (0.04, 0.04, 0.045), roughness=0.45),
            "orange": pscene.material("m_orange", (0.86, 0.36, 0.07), roughness=0.42),
            "green": pscene.material("m_green", (0.13, 0.52, 0.26), roughness=0.40),
            "blue": pscene.material("m_blue", (0.10, 0.34, 0.72), roughness=0.40),
            "gray": pscene.material("m_gray", (0.72, 0.73, 0.75), roughness=0.35, metallic=0.35),
            "white": pscene.material("m_white", (0.94, 0.94, 0.92), roughness=0.55),
            "ceramic": pscene.material("m_ceramic", (0.28, 0.25, 0.24), roughness=0.55, noise=0.35, noise_scale=80),
            "glass": pscene.material("m_glass", (0.82, 0.90, 0.94), roughness=0.12),
        }

        self.movables = []  # list of (root_obj, start_pos, final_pos)
        self.wires = []
        self.switch_pivot = None
        self.rheostat_slider = None
        self.rheostat_center = Vector((0, 0, self.table_h))
        self.v_needle = None
        self.a_needle = None
        self.knob_pivots = []
        self.con_panel = None
        self.led_digits = []
        self.read_targets = []

        if self.style == "exam_bench":
            self._build_exam_bench(rng)
        else:
            self._build_integrated_console(rng)
        self._build_paper_and_pen(rng)

    def _register_movable(self, name: str, final_pos: Vector, offset: Vector):
        root = pscene.empty(name, final_pos)
        self.movables.append((root, final_pos + offset, final_pos.copy()))
        return root

    def _build_meter(self, name: str, loc: Vector, frame_mat, needle_name: str, rng: random.Random):
        root = self._register_movable(name, loc, Vector((rng.uniform(-0.035, 0.035), rng.uniform(0.02, 0.045), 0)))
        pscene.add_box(f"{name}_base", (0.11, 0.085, 0.018), (0, 0, 0.009), self.mats["black"], parent=root)
        tilt = pscene.empty(f"{name}_tilt", (0, 0.005, 0.042))
        tilt.parent = root
        tilt.rotation_euler = (math.radians(36), 0, 0)
        pscene.add_box(f"{name}_case", (0.105, 0.072, 0.048), (0, 0, 0), frame_mat, parent=tilt)
        pscene.add_box(f"{name}_dial", (0.084, 0.052, 0.004), (0, 0.004, 0.025), self.mats["white"], parent=tilt)
        for tick in range(-3, 4):
            a = tick * 0.22
            pscene.add_box(f"{name}_t{tick}", (0.002, 0.007, 0.002),
                           (0.028 * math.sin(a), -0.010 + 0.028 * math.cos(a), 0.028),
                           self.mats["black"], rotation=(0, 0, -a), parent=tilt)
        needle_pivot = pscene.empty(needle_name, (0, -0.012, 0.029))
        needle_pivot.parent = tilt
        pscene.add_box(f"{needle_name}_bar", (0.0022, 0.030, 0.0018), (0, 0.015, 0), self.mats["red"], parent=needle_pivot)
        p_neg = add_post(f"{name}_neg", Vector((-0.032, -0.032, 0.018)), self.mats["black"], parent=root)
        p_pos = add_post(f"{name}_pos", Vector((0.032, -0.032, 0.018)), self.mats["red"], parent=root)
        self.read_targets.append(loc + Vector((0, 0, 0.06)))
        return loc + p_neg, loc + p_pos, needle_pivot

    def _build_exam_bench(self, rng: random.Random) -> None:
        z = self.table_h
        # 1. Power source (battery holder or student PSU)
        pwr_loc = Vector((0.23 + rng.uniform(-0.02, 0.02), 0.10 + rng.uniform(-0.02, 0.02), z))
        pwr_root = self._register_movable("power", pwr_loc, Vector((0.03, 0.035, 0)))
        if rng.random() < 0.65:
            base_mat = self.mats["orange"] if rng.random() < 0.6 else self.mats["black"]
            pscene.add_box("bat_box", (0.125, 0.075, 0.024), (0, 0, 0.012), base_mat, parent=pwr_root)
            for dy in (-0.016, 0.016):
                pscene.add_cylinder("cell", 0.011, 0.062, (0, dy, 0.025), self.mats["blue"],
                                    rotation=(0, math.pi / 2, 0), vertices=16, parent=pwr_root)
                pscene.add_cylinder("cap", 0.004, 0.005, (0.033, dy, 0.025), self.mats["copper"],
                                    rotation=(0, math.pi / 2, 0), vertices=10, parent=pwr_root)
        else:
            pscene.add_box("psu_box", (0.14, 0.11, 0.075), (0, 0, 0.0375), self.mats["gray"], parent=pwr_root)
            pscene.add_box("psu_face", (0.132, 0.004, 0.065), (0, -0.056, 0.0375), self.mats["black"], parent=pwr_root)
        pwr_pos = pwr_loc + add_post("pwr_pos", Vector((-0.042, -0.030, 0.024)), self.mats["red"], parent=pwr_root)
        pwr_neg = pwr_loc + add_post("pwr_neg", Vector((0.042, -0.030, 0.024)), self.mats["black"], parent=pwr_root)

        # 2. Single-pole knife switch
        sw_loc = Vector((0.21 + rng.uniform(-0.02, 0.02), -0.10 + rng.uniform(-0.02, 0.02), z))
        sw_root = self._register_movable("switch", sw_loc, Vector((0.035, -0.025, 0)))
        pscene.add_box("sw_base", (0.082, 0.046, 0.014), (0, 0, 0.007), self.mats["black"], parent=sw_root)
        sw_p0 = sw_loc + add_post("sw_p0", Vector((-0.028, 0, 0.014)), self.mats["copper"], parent=sw_root, radius=0.0045)
        sw_p1 = sw_loc + add_post("sw_p1", Vector((0.028, 0, 0.014)), self.mats["copper"], parent=sw_root, radius=0.0045)
        self.switch_pivot = pscene.empty("switch_pivot", (0.026, 0, 0.022))
        self.switch_pivot.parent = sw_root
        pscene.add_box("blade", (0.054, 0.005, 0.008), (-0.027, 0, 0), self.mats["copper"], parent=self.switch_pivot)
        pscene.add_cylinder("sw_knob", 0.006, 0.016, (-0.056, 0, 0.004), self.mats["black"], vertices=12, parent=self.switch_pivot)

        # 3. Sliding rheostat
        rh_loc = Vector((0.03 + rng.uniform(-0.015, 0.015), -0.02 + rng.uniform(-0.015, 0.015), z))
        rh_root = self._register_movable("rheostat", rh_loc, Vector((0.02, -0.035, 0)))
        self.rheostat_center = rh_loc
        for sx in (-0.088, 0.088):
            pscene.add_box("rh_leg", (0.016, 0.052, 0.054), (sx, 0, 0.027), self.mats["black"], parent=rh_root)
        pscene.add_cylinder("rh_coil", 0.020, 0.162, (0, 0, 0.030), self.mats["ceramic"],
                            rotation=(0, math.pi / 2, 0), vertices=20, parent=rh_root)
        pscene.add_cylinder("rh_rod", 0.0035, 0.185, (0, 0, 0.062), self.mats["steel"],
                            rotation=(0, math.pi / 2, 0), vertices=12, parent=rh_root)
        self.rheostat_slider = pscene.empty("rheostat_slider", (0.0, 0, 0.062))
        self.rheostat_slider.parent = rh_root
        pscene.add_box("rh_knob", (0.026, 0.024, 0.022), (0, 0, 0.006), self.mats["black"], parent=self.rheostat_slider)
        rh_p0 = rh_loc + add_post("rh_p0", Vector((-0.086, -0.018, 0.054)), self.mats["black"], parent=rh_root)
        rh_p1 = rh_loc + add_post("rh_p1", Vector((0.086, 0.018, 0.054)), self.mats["red"], parent=rh_root)

        # 4. Voltmeter V & Ammeter A
        v_loc = Vector((0.11 + rng.uniform(-0.015, 0.015), 0.12 + rng.uniform(-0.015, 0.015), z))
        v_neg, v_pos, self.v_needle = self._build_meter("voltmeter", v_loc, self.mats["green"], "v_needle", rng)
        a_loc = Vector((-0.05 + rng.uniform(-0.015, 0.015), 0.11 + rng.uniform(-0.015, 0.015), z))
        a_neg, a_pos, self.a_needle = self._build_meter("ammeter", a_loc, self.mats["blue"], "a_needle", rng)

        # 5. Fixed resistor / bulb holder
        load_loc = Vector((-0.06 + rng.uniform(-0.015, 0.015), -0.09 + rng.uniform(-0.015, 0.015), z))
        load_root = self._register_movable("load", load_loc, Vector((-0.03, -0.025, 0)))
        pscene.add_box("load_base", (0.078, 0.048, 0.014), (0, 0, 0.007), self.mats["black"], parent=load_root)
        if rng.random() < 0.5:
            pscene.add_cylinder("res_body", 0.009, 0.036, (0, 0, 0.024), self.mats["ceramic"],
                                rotation=(0, math.pi / 2, 0), vertices=14, parent=load_root)
        else:
            pscene.add_cylinder("bulb_soc", 0.012, 0.014, (0, 0, 0.021), self.mats["copper"], vertices=16, parent=load_root)
            pscene.add_sphere("bulb", 0.014, (0, 0, 0.038), self.mats["glass"], parent=load_root)
        ld_p0 = load_loc + add_post("ld_p0", Vector((-0.026, -0.012, 0.014)), self.mats["black"], parent=load_root)
        ld_p1 = load_loc + add_post("ld_p1", Vector((0.026, -0.012, 0.014)), self.mats["red"], parent=load_root)

        # 6. 5 or 6 curved red/black wires parked at +X side before wire_connect
        pairs = [
            (pwr_pos, sw_p1, "red"),
            (sw_p0, rh_p1, "red"),
            (rh_p0, ld_p1, "wire_black"),
            (ld_p0, a_pos, "red"),
            (a_neg, pwr_neg, "wire_black"),
            (ld_p1, v_pos, "red"),
        ]
        n_wires = rng.choice((5, 6))
        for idx, (dst0, dst1, m_key) in enumerate(pairs[:n_wires]):
            wx = 0.34 + (idx % 3) * 0.032
            wy = -0.14 + (idx // 3) * 0.04
            park0 = Vector((wx, wy, z + 0.004))
            park1 = Vector((wx + 0.022, wy + 0.24, z + 0.004))
            w_obj = make_wire(f"wire_{idx}", self.mats[m_key])
            self.wires.append({
                "obj": w_obj, "park0": park0, "park1": park1, "dst0": dst0, "dst1": dst1,
                "arch": rng.uniform(0.032, 0.055), "bow": rng.uniform(-0.028, 0.028),
            })

    def _add_led_digit(self, name: str, origin: Vector, parent, led_mat):
        # 7-segment bars in XZ plane tilted with the console panel
        segs = []
        w, t = 0.013, 0.0032
        layout = [
            (0, 0.016, w, t), (0.008, 0.008, t, w), (0.008, -0.008, t, w),
            (0, -0.016, w, t), (-0.008, -0.008, t, w), (-0.008, 0.008, t, w), (0, 0, w, t),
        ]
        for s_idx, (dx, dz, sx, sz) in enumerate(layout):
            bar = pscene.add_box(f"{name}_s{s_idx}", (sx, 0.002, sz), origin + Vector((dx, 0, dz)), led_mat, parent=parent)
            segs.append(bar)
        return segs

    def _build_integrated_console(self, rng: random.Random) -> None:
        z = self.table_h
        con_loc = Vector((0.07 + rng.uniform(-0.015, 0.015), 0.07 + rng.uniform(-0.015, 0.015), z))
        con_root = self._register_movable("console", con_loc, Vector((0.02, 0.03, 0)))
        pscene.add_box("con_body", (0.34, 0.145, 0.095), (0, 0.048, 0.0475), self.mats["gray"], parent=con_root)
        pscene.add_box("con_base", (0.33, 0.088, 0.011), (0, -0.070, 0.0055), self.mats["dark_metal"], parent=con_root)
        panel = pscene.empty("con_panel", (0, -0.082, 0.074))
        panel.parent = con_root
        panel.rotation_euler = (math.radians(-32), 0, 0)
        self.con_panel = panel
        panel_rot = panel.rotation_euler.to_matrix()
        pscene.add_box("panel_plate", (0.33, 0.008, 0.14), (0, 0, 0), self.mats["white"], parent=panel)

        # Two glowing red LED windows (each 2 digits)
        led_mat = emissive_material("led_red", (1.0, 0.07, 0.04), strength=7.5)
        for w_idx, wx in enumerate((-0.085, 0.065)):
            pscene.add_box(f"led_win_{w_idx}", (0.082, 0.003, 0.048), (wx, -0.007, 0.034), self.mats["black"], parent=panel)
            d0 = self._add_led_digit(f"led_{w_idx}_d0", Vector((wx - 0.017, -0.011, 0.034)), panel, led_mat)
            d1 = self._add_led_digit(f"led_{w_idx}_d1", Vector((wx + 0.015, -0.011, 0.034)), panel, led_mat)
            self.led_digits.extend((d0, d1))
            self.read_targets.append(con_loc + panel.location + panel_rot @ Vector((wx, -0.011, 0.034)))

        # 2-3 rotary knobs with white indicator bars
        n_knobs = rng.choice((2, 3))
        knob_xs = (-0.095, 0.085) if n_knobs == 2 else (-0.105, -0.005, 0.095)
        for k_idx, kx in enumerate(knob_xs):
            kp = pscene.empty(f"knob_{k_idx}", (kx, -0.008, -0.015))
            kp.parent = panel
            pscene.add_cylinder(f"knob_cyl_{k_idx}", 0.016, 0.016, (0, -0.009, 0),
                                self.mats["black"] if k_idx % 2 == 0 else self.mats["dark_metal"],
                                rotation=(math.pi / 2, 0, 0), vertices=20, parent=kp)
            pscene.add_box(f"knob_mark_{k_idx}", (0.003, 0.0025, 0.013), (0, -0.0195, 0.006), self.mats["white"], parent=kp)
            self.knob_pivots.append(kp)

        # Toggle switch + lower panel banana sockets
        self.switch_pivot = pscene.empty("con_switch", (0.135, -0.008, 0.034))
        self.switch_pivot.parent = panel
        pscene.add_cylinder("con_tog", 0.004, 0.016, (0, -0.009, 0), self.mats["steel"],
                            rotation=(math.pi / 2, 0, 0), vertices=12, parent=self.switch_pivot)
        panel_sockets = []
        for s_idx, sx in enumerate((-0.11, -0.065, -0.02, 0.025, 0.07, 0.115)):
            m_key = "red" if s_idx % 2 == 0 else "black"
            pscene.add_cylinder(f"sock_{s_idx}", 0.0055, 0.010, (sx, -0.0095, -0.052), self.mats[m_key],
                                rotation=(math.pi / 2, 0, 0), vertices=14, parent=panel)
            panel_sockets.append(con_loc + panel.location + panel_rot @ Vector((sx, -0.014, -0.052)))

        # Companion decade/resistor box
        box_loc = Vector((-0.05 + rng.uniform(-0.015, 0.015), -0.12 + rng.uniform(-0.015, 0.015), z))
        box_root = self._register_movable("decade_box", box_loc, Vector((-0.035, -0.025, 0)))
        pscene.add_box("dec_body", (0.11, 0.075, 0.042), (0, 0, 0.021), self.mats["dark_metal"], parent=box_root)
        b_p0 = box_loc + add_post("dec_p0", Vector((-0.032, -0.018, 0.042)), self.mats["black"], parent=box_root)
        b_p1 = box_loc + add_post("dec_p1", Vector((0.032, -0.018, 0.042)), self.mats["red"], parent=box_root)
        b_p2 = box_loc + add_post("dec_p2", Vector((0.0, 0.018, 0.042)), self.mats["red"], parent=box_root)

        pairs = [
            (panel_sockets[0], b_p1, "red"),
            (b_p0, panel_sockets[1], "wire_black"),
            (panel_sockets[2], panel_sockets[4], "red"),
            (panel_sockets[3], b_p2, "wire_black"),
            (panel_sockets[5], b_p0, "red"),
        ]
        n_wires = rng.choice((4, 5))
        for idx, (dst0, dst1, m_key) in enumerate(pairs[:n_wires]):
            wx = 0.29 + (idx % 3) * 0.032
            wy = -0.13 + (idx // 3) * 0.04
            park0 = Vector((wx, wy, z + 0.004))
            park1 = Vector((wx + 0.020, wy + 0.21, z + 0.004))
            self.wires.append({
                "obj": make_wire(f"wire_{idx}", self.mats[m_key]),
                "park0": park0, "park1": park1, "dst0": dst0, "dst1": dst1,
                "arch": rng.uniform(0.030, 0.050), "bow": rng.uniform(-0.025, 0.025),
            })

    def _build_paper_and_pen(self, rng: random.Random) -> None:
        z = self.table_h
        self.paper_pos = Vector((-0.24 + rng.uniform(-0.015, 0.015), -0.02 + rng.uniform(-0.015, 0.015), z + 0.0015))
        paper_root = pscene.empty("paper", self.paper_pos)
        pscene.add_box("sheet", (0.19, 0.25, 0.002), (0, 0, 0), self.mats["white"], parent=paper_root)
        for row in range(-3, 4):
            pscene.add_box(f"line_{row}", (0.145, 0.0018, 0.0006), (0, row * 0.028, 0.0012), self.mats["gray"], parent=paper_root)
        self.pen_rest = self.paper_pos + Vector((-0.11, -0.02, 0.006))
        self.pen = pscene.empty("pen", self.pen_rest)
        pscene.add_cylinder("pen_barrel", 0.0045, 0.125, (0, 0, 0.062), self.mats["blue"], vertices=10, parent=self.pen)
        pscene.add_cylinder("pen_tip", 0.0025, 0.016, (0, 0, 0.004), self.mats["steel"], vertices=8, parent=self.pen)


def set_led_digit(bars: list, digit_char: str, frame: int) -> None:
    pattern = DIGIT_SEGMENTS.get(digit_char, DIGIT_SEGMENTS["0"])
    for bar, on in zip(bars, pattern):
        bar.hide_render = not bool(on)
        bar.keyframe_insert("hide_render", frame=frame)


def plan_steps(rng: random.Random) -> tuple[list, float]:
    raw = [rng.uniform(*DURATIONS[s]) for s in STEPS]
    total = sum(raw)
    if not (36.0 <= total <= 46.0):
        target = rng.uniform(37.0, 44.5)
        raw = [d * target / total for d in raw]
    plan, cursor = [], 0.0
    for step, dur in zip(STEPS, raw):
        plan.append((step, cursor, cursor + dur))
        cursor += dur
    return plan, cursor


def smooth_poses(poses: list[Pose]) -> None:
    alpha = 1.0 - math.exp(-1.0 / (FPS * 0.24))
    for seq in (poses, reversed(poses)):
        seq_list = list(seq)
        prev = seq_list[0]
        for p in seq_list[1:]:
            p.left = mix(prev.left, p.left, alpha)
            p.right = mix(prev.right, p.right, alpha)
            p.lean = mix(prev.lean, p.lean, alpha)
            p.gaze = mix(prev.gaze, p.gaze, alpha)
            prev = p


def right_hand_pinch(person: Human) -> Vector:
    """World-space pinch center between the posed right index finger and thumb."""
    mw = person.rig.matrix_world
    pb = person.rig.pose.bones
    if "index_02_r" in pb and "thumb_03_r" in pb:
        return 0.5 * (mw @ pb["index_02_r"].tail + mw @ pb["thumb_03_r"].tail)
    wrist, tip = person.hand_segments()[1]
    return wrist.lerp(tip, 0.52)


def electricity_reach_lean(person: Human, point: Vector, side: float) -> float:
    """Smallest forward bend (radians) that brings the MPFB shoulder within realistic arm reach of `point`."""
    h = person.height
    local = person.to_local(point)
    if local.y < 0.15 * h:
        return 0.0
    reach = 0.235 * h
    for step in range(25):
        lean = min(1.15, step * 0.05)
        shoulder = Vector((side * 0.12 * h, 0.29 * h * math.sin(lean), 0.53 * h + 0.29 * h * math.cos(lean)))
        if (local - shoulder).length <= reach:
            return min(1.10, lean)
    return 1.10


def wrist_for_target(person: Human, target: Vector, hand_len: float = 0.075, z_lift: float = 0.004) -> Vector:
    """Approximate wrist IK target backed off along the right forearm approach so curled fingers land on target."""
    elbow_est = person.world(Vector((0.17 * person.height, 0.04 * person.height, target.z + 0.11)))
    approach = target - elbow_est
    if approach.length > 1e-4:
        approach.normalize()
    else:
        approach = person.offset(0.0, -1.0, -0.3).normalized()
    return target - approach * hand_len + Vector((0.0, 0.0, z_lift))


def animate_scene(rng: random.Random, lab: ElectricityLab, person: Human, plan: list, frames: int) -> None:
    h, z_tbl = person.height, lab.table_h
    rest_l = person.world(Vector((-0.14 * h, 0.14 * h, z_tbl + 0.03)))
    rest_r = person.world(Vector((0.14 * h, 0.14 * h, z_tbl + 0.03)))
    read_l = person.world(Vector((-0.15 * h, 0.08 * h, z_tbl + 0.02)))
    read_r = person.world(Vector((0.15 * h, 0.08 * h, z_tbl + 0.02)))
    bench_center = Vector((0.02, 0.0, z_tbl + 0.06))
    meter_gaze = lab.read_targets[0] if lab.read_targets else bench_center

    poses = []
    frame_steps = []
    wire_states = []
    inst_states = []
    pen_states = []
    movable_fracs = []
    t_seed = rng.uniform(0.0, 10.0)

    for frame in range(frames):
        t = frame / FPS
        active = next((p for p in plan if p[1] <= t < p[2]), plan[-1])
        step, t0, t1 = active
        phase = max(0.0, min(1.0, (t - t0) / max(1e-4, t1 - t0)))
        wig = Vector((0.008 * math.sin(6.5 * t + t_seed), 0.005 * math.sin(9.0 * t), 0.006 * math.sin(4.5 * t)))

        left, right = rest_l + wig, rest_r - wig
        grip = (0.2, 0.2)
        gaze = meter_gaze
        lean = 0.22
        mov_k = 1.0
        sw_angle = 0.0
        slider_x = -0.055
        knob_angle = 0.2
        needle_v, needle_a = 0.42, 0.38
        led_vals = ("1", "2", "0", "8")
        pen_pose = (lab.pen_rest, Euler((math.pi / 2, 0.1, 0.35)))
        w_coords = [(w["dst0"], w["dst1"]) for w in lab.wires]

        if step == "handle_equipment":
            mov_k = smoothstep(0.08, 0.92, phase)
            n_mov = max(1, len(lab.movables))
            idx = min(n_mov - 1, int(phase * n_mov))
            target_obj = lab.movables[idx][2]
            if target_obj.x >= 0:
                left = target_obj + Vector((0.0, 0.03, 0.055)) + wig * 0.5
                right = rest_r + Vector((0, 0.05, 0.03)) + wig
            else:
                right = target_obj + Vector((0.0, 0.03, 0.055)) + wig * 0.5
                left = rest_l + Vector((0, 0.05, 0.03)) + wig
            grip = (0.65, 0.65)
            gaze = target_obj + Vector((0, 0, 0.03))
            lean = min(1.05, max(electricity_reach_lean(person, left, -1), electricity_reach_lean(person, right, 1), 0.30))
            sw_angle = math.radians(52) if lab.style == "exam_bench" else math.radians(-28)
            needle_v, needle_a = -0.45, -0.45
            led_vals = ("0", "0", "0", "0")
            w_coords = [(w["park0"], w["park1"]) for w in lab.wires]

        elif step == "wire_connect":
            n_w = len(lab.wires)
            slot = min(n_w - 1, int(phase * n_w))
            local_p = phase * n_w - slot
            w_coords = []
            for k, w in enumerate(lab.wires):
                if k < slot:
                    w_coords.append((w["dst0"], w["dst1"]))
                elif k > slot:
                    w_coords.append((w["park0"], w["park1"]))
                else:
                    if local_p < 0.5:
                        u = smoothstep(0.05, 0.95, local_p * 2.0)
                        cur0 = mix(w["park0"], w["dst0"], u) + Vector((0, 0, 0.045 * math.sin(math.pi * u)))
                        cur1 = w["park1"]
                        hand_pt = cur0 + Vector((0, 0.015, 0.035))
                        if cur0.x >= 0:
                            left = hand_pt
                            right = w["park1"] + Vector((0, 0.02, 0.04))
                        else:
                            right = hand_pt
                            left = w["park0"] + Vector((0, 0.02, 0.04))
                        gaze = cur0
                    else:
                        u = smoothstep(0.05, 0.95, (local_p - 0.5) * 2.0)
                        cur0 = w["dst0"]
                        cur1 = mix(w["park1"], w["dst1"], u) + Vector((0, 0, 0.045 * math.sin(math.pi * u)))
                        hand_pt = cur1 + Vector((0, 0.015, 0.035))
                        if cur1.x >= 0:
                            left = hand_pt
                            right = cur0 + Vector((0, 0.02, 0.05))
                        else:
                            right = hand_pt
                            left = cur0 + Vector((0, 0.02, 0.05))
                        gaze = cur1
                    w_coords.append((cur0, cur1))
            grip = (0.85, 0.85)
            lean = min(1.05, max(electricity_reach_lean(person, left, -1), electricity_reach_lean(person, right, 1), 0.30))
            sw_angle = math.radians(52) if lab.style == "exam_bench" else math.radians(-28)
            needle_v, needle_a = -0.45, -0.45
            led_vals = ("0", "0", "0", "0")

        elif step == "adjust_instrument":
            sw_u = smoothstep(0.0, 0.25, phase)
            sw_angle = mix(math.radians(52), 0.0, sw_u) if lab.style == "exam_bench" else mix(math.radians(-28), math.radians(24), sw_u)
            sweep = 0.5 - 0.5 * math.cos(2.0 * math.pi * max(0.0, phase - 0.22) / 0.78)
            slider_x = mix(-0.058, 0.058, sweep)
            knob_angle = mix(-0.9, 1.4, sweep)
            if lab.style == "exam_bench":
                if phase < 0.25:
                    sw_pt = lab.movables[1][2]
                    left = sw_pt + Vector((-0.02, 0.02, 0.055))
                    right = read_r
                    gaze = sw_pt
                else:
                    slider_world = lab.rheostat_center + Vector((slider_x, 0.0, 0.077))
                    right = wrist_for_target(person, slider_world, hand_len=0.075, z_lift=0.004)
                    left = read_l
                    gaze = slider_world
                needle_v = mix(-0.42, 0.55, sweep) * sw_u
                needle_a = mix(-0.42, 0.48, sweep) * sw_u
            else:
                con_pt = lab.movables[0][2]
                if phase < 0.25:
                    left = con_pt + Vector((0.12, -0.05, 0.11))
                    right = read_r
                    gaze = con_pt + Vector((0, -0.04, 0.08))
                else:
                    kp = lab.knob_pivots[0]
                    panel_rot = lab.con_panel.rotation_euler.to_matrix()
                    knob_world = con_pt + lab.con_panel.location + panel_rot @ (kp.location + Vector((0.0, -0.016, 0.004)))
                    right = wrist_for_target(person, knob_world, hand_len=0.075, z_lift=0.004)
                    left = read_l
                    gaze = knob_world + Vector((0.0, 0.0, 0.02))
                step_d = int(sweep * 4)
                led_vals = ("1", str(min(9, 2 + step_d)), "0", str(min(9, 4 + step_d)))
            grip = (0.78, 0.78)
            if phase >= 0.25:
                lean = min(0.95, max(electricity_reach_lean(person, left, -1), electricity_reach_lean(person, right, 1), 0.42))
            else:
                lean = min(1.05, max(electricity_reach_lean(person, left, -1), electricity_reach_lean(person, right, 1), 0.30))

        elif step == "read_instrument":
            left, right = read_l + wig * 0.4, read_r - wig * 0.4
            grip = (0.15, 0.15)
            lean = 0.28 + 0.04 * math.sin(1.2 * t)
            if len(lab.read_targets) >= 2:
                scan = 0.5 + 0.5 * math.sin(1.6 * t)
                gaze = mix(lab.read_targets[0], lab.read_targets[1], scan)
            sw_angle = 0.0 if lab.style == "exam_bench" else math.radians(24)
            slider_x = 0.042
            knob_angle = 1.15
            needle_v, needle_a = 0.48, 0.42
            led_vals = ("1", "5", "0", "8")

        else:  # write_record
            write_pt = lab.paper_pos + Vector((0.035 * math.sin(3.6 * t), 0.045 * (0.4 - phase), 0.052))
            left = rest_l + Vector((0.02, 0.04, 0.0)) + wig * 0.2
            right = write_pt + Vector((-0.02, 0.060, 0.048))
            grip = (0.22, 0.85)
            gaze = write_pt
            lean = min(0.75, max(electricity_reach_lean(person, right, 1), 0.34))
            sw_angle = 0.0 if lab.style == "exam_bench" else math.radians(24)
            slider_x = 0.042
            knob_angle = 1.15
            needle_v, needle_a = 0.48, 0.42
            led_vals = ("1", "5", "0", "8")
            pen_pose = (write_pt, Euler((0.45, -0.35, 0.25)))

        poses.append(Pose(left=left, right=right, lean=lean, gaze=gaze, grip=grip))
        frame_steps.append((step, phase))
        wire_states.append(w_coords)
        inst_states.append((sw_angle, slider_x, knob_angle, needle_v, needle_a, led_vals))
        pen_states.append(pen_pose)
        movable_fracs.append(mov_k)

    smooth_poses(poses)
    write_start_frame = next((i for i, (s, _) in enumerate(frame_steps) if s == "write_record"), frames)

    for frame in range(frames):
        pose = poses[frame]
        step, phase = frame_steps[frame]
        person.key_pose(frame, pose)

        mov_k = movable_fracs[frame]
        for root, p_start, p_end in lab.movables:
            pscene.key(root, frame, location=mix(p_start, p_end, mov_k))

        sw_angle, slider_x, knob_angle, needle_v, needle_a, led_vals = inst_states[frame]
        if lab.switch_pivot:
            rot = (0, sw_angle, 0) if lab.style == "exam_bench" else (sw_angle, 0, 0)
            pscene.key(lab.switch_pivot, frame, rotation=rot)
        if lab.rheostat_slider:
            pscene.key(lab.rheostat_slider, frame, location=(slider_x, 0, 0.062))
        if lab.v_needle:
            pscene.key(lab.v_needle, frame, rotation=(0, 0, -needle_v))
        if lab.a_needle:
            pscene.key(lab.a_needle, frame, rotation=(0, 0, -needle_a))
        for k_idx, kp in enumerate(lab.knob_pivots):
            pscene.key(kp, frame, rotation=(0, knob_angle * (1.0 if k_idx % 2 == 0 else -0.7), 0))
        for d_idx, bars in enumerate(lab.led_digits):
            set_led_digit(bars, led_vals[d_idx % len(led_vals)], frame)

        for w, (p0, p1) in zip(lab.wires, wire_states[frame]):
            key_wire(w["obj"], frame, p0, p1, arch_h=w["arch"], side_bow=w["bow"])

        if step == "adjust_instrument" and phase >= 0.25:
            adj_u = smoothstep(0.25, 0.35, phase) * smoothstep(1.0, 0.92, phase)
            if adj_u > 0.0:
                ik_r = person.targets["r"][0]
                for max_corr in (0.12, 0.08, 0.05, 0.03):
                    bpy.context.scene.frame_set(frame)
                    if lab.style == "exam_bench":
                        adj_target = lab.rheostat_slider.matrix_world @ Vector((0.0, 0.0, 0.015))
                    else:
                        adj_target = lab.knob_pivots[0].matrix_world @ Vector((0.0, -0.016, 0.004))
                    err = adj_target - right_hand_pinch(person)
                    if err.length > max_corr:
                        err = err.normalized() * max_corr
                    ik_r.location = ik_r.location + err * adj_u
                    ik_r.keyframe_insert("location", frame=frame)

        pen_loc, pen_rot = pen_states[frame]
        if step == "write_record":
            bpy.context.scene.frame_set(frame)
            pinch = right_hand_pinch(person)
            wrist_r = person.rig.matrix_world @ person.rig.pose.bones["hand_r"].head
            write_pt = pen_states[frame][0]
            forearm_dir = wrist_r - pinch
            if forearm_dir.length > 1e-4:
                forearm_dir.normalize()
            else:
                forearm_dir = Vector((-0.25, 0.65, 0.70)).normalized()
            pen_z = (forearm_dir * 0.55 + Vector((-0.15, 0.30, 0.85))).normalized()
            raw_dir = pinch - Vector((write_pt.x, write_pt.y, lab.paper_pos.z))
            if raw_dir.length > 0.025 and raw_dir.z > 0.01:
                pen_z = (pen_z * 0.5 + raw_dir.normalized() * 0.5).normalized()
            held_quat = pen_z.to_track_quat("Z", "Y")
            held_loc = pinch - held_quat.to_matrix() @ Vector((0.0, 0.0, 0.045))
            held_loc.z = max(held_loc.z, lab.paper_pos.z + 0.002)
            w_frames = frame - write_start_frame
            if w_frames < 2:
                u = smoothstep(0.0, 2.0, float(w_frames + 0.5))
                rest_quat = Euler((math.pi / 2, 0.1, 0.35)).to_quaternion()
                pen_loc = mix(lab.pen_rest, held_loc, u)
                pen_rot = rest_quat.slerp(held_quat, u).to_euler()
            else:
                pen_loc = held_loc
                pen_rot = held_quat.to_euler()
        pscene.key(lab.pen, frame, location=pen_loc, rotation=pen_rot)


def setup_camera(rng: random.Random, lab: ElectricityLab, frames: int) -> str:
    cam_type = rng.choice(("front_oblique", "side_closeup", "high_exam"))
    z = lab.table_h
    if cam_type == "front_oblique":
        yaw = rng.choice((-1, 1)) * rng.uniform(0.28, 0.55)
        dist = rng.uniform(1.15, 1.45)
        dz = rng.uniform(0.36, 0.54)
        lens = rng.uniform(26, 34)
        focus = Vector((0.0, 0.04, z + 0.22))
    elif cam_type == "side_closeup":
        yaw = rng.choice((-1, 1)) * rng.uniform(0.65, 0.95)
        dist = rng.uniform(0.86, 1.10)
        dz = rng.uniform(0.30, 0.45)
        lens = rng.uniform(28, 36)
        focus = Vector((-0.02, 0.0, z + 0.10))
    else:  # high_exam
        yaw = rng.uniform(-0.32, 0.32)
        dist = rng.uniform(0.90, 1.14)
        dz = rng.uniform(0.70, 0.92)
        lens = rng.uniform(24, 30)
        focus = Vector((-0.03, 0.02, z + 0.06))

    pos = focus + Vector((math.sin(yaw) * dist, -math.cos(yaw) * dist, dz))
    bpy.ops.object.camera_add(location=pos)
    cam = bpy.context.active_object
    cam.data.lens = lens
    cam.data.sensor_width = 36
    base = (focus - pos).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    handheld = rng.random() < 0.4
    shake, drift = Vector((0, 0, 0)), Vector((0, 0, 0))
    for frame in range(frames):
        if handheld:
            shake = shake * 0.8 + Vector((rng.gauss(0, 0.0025), rng.gauss(0, 0.0025), rng.gauss(0, 0.0025)))
            drift = drift * 0.98 + Vector((rng.gauss(0, 0.0015), rng.gauss(0, 0.0015), 0))
        pscene.key(cam, frame, location=pos + drift, rotation=Euler((base.x + shake.x, base.y + shake.y * 0.3, base.z + shake.z)))
    return cam_type


def build_scene(rng: random.Random, index: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pscene.setup_world(rng)
    pscene.setup_ground(rng)
    pscene.setup_clutter(rng)
    lab = ElectricityLab(rng, index)
    plan, total = plan_steps(rng)
    frames = int(round(total * FPS))
    person = Human(rng, lab)
    person.place = Vector((rng.uniform(-0.04, 0.04), lab.table_size[1] / 2 + rng.uniform(0.01, 0.05), 0.0))
    person.facing = math.pi + rng.uniform(-0.16, 0.16)
    person.rig.location = person.place
    person.rig.rotation_euler = (0, 0, person.facing - math.pi)
    bpy.context.view_layer.update()
    person._calibrate_poles()
    animate_scene(rng, lab, person, plan, frames)
    cam_type = setup_camera(rng, lab, frames)
    return lab, person, plan, total, frames, cam_type


def write_segments_csv(path: Path, plan: list, frames: int) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["segment_id", "start_s", "end_s", "start_frame", "end_frame", "step_label", "action_label"])
        for idx, (step, start_s, end_s) in enumerate(plan, 1):
            f0 = 0 if idx == 1 else int(round(start_s * FPS))
            f1 = (frames - 1) if idx == len(plan) else max(f0, int(round(end_s * FPS)) - 1)
            writer.writerow([idx, round(start_s, 2), round(end_s, 2), f0, f1, step, step])


def make_video(index: int, root: Path, seed: int, prefix: str) -> dict:
    t0 = time.perf_counter()
    rng = random.Random(seed * 1000 + index)
    lab, person, plan, total, frames, cam_type = build_scene(rng, index)
    video_id = f"{prefix}{index:03d}"
    vid_dir = root / video_id
    frames_dir = vid_dir / "frames_5fps"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pscene.setup_render(rng, frames_dir, frames)
    (vid_dir / "hand_boxes.json").write_text(json.dumps(pscene.hand_boxes(person, frames)), encoding="utf-8")
    bpy.ops.render.render(animation=True)
    write_segments_csv(vid_dir / "action_segments.csv", plan, frames)
    info = {
        "id": video_id,
        "style": lab.style,
        "camera": cam_type,
        "seconds": round(total, 2),
        "frames": frames,
        "fps": FPS,
        "render_elapsed_s": round(time.perf_counter() - t0, 2),
        "segments": [(s, round(a, 2), round(b, 2)) for s, a, b in plan],
    }
    (vid_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--prefix", default="elec_b3d")
    parser.add_argument("--still", type=float, default=None, help="render one frame at this fraction [0..1] per step")
    args = parser.parse_args(argv)

    for index in range(args.start, args.start + args.count):
        if args.still is not None:
            args.root.mkdir(parents=True, exist_ok=True)
            rng = random.Random(args.seed * 1000 + index)
            lab, person, plan, total, frames, cam_type = build_scene(rng, index)
            pscene.setup_render(rng, args.root, frames)
            frac = max(0.0, min(1.0, args.still))
            metrics = {}
            for step_idx, (step, start, end) in enumerate(plan):
                frame = min(frames - 1, max(0, int((start + (end - start) * frac) * FPS)))
                bpy.context.scene.frame_set(frame)
                if step == "adjust_instrument":
                    pinch = right_hand_pinch(person)
                    target_w = (lab.rheostat_slider.matrix_world @ Vector((0.0, 0.0, 0.015))) if lab.style == "exam_bench" else (lab.knob_pivots[0].matrix_world @ Vector((0.0, -0.016, 0.004)))
                    metrics["adjust_fingertip_to_target_m"] = round((pinch - target_w).length, 4)
                elif step == "write_record":
                    pinch = right_hand_pinch(person)
                    pen_grip = lab.pen.matrix_world @ Vector((0.0, 0.0, 0.045))
                    metrics["pen_to_hand_m"] = round((pen_grip - pinch).length, 4)
                    metrics["pen_tip_above_paper_m"] = round(lab.pen.matrix_world.translation.z - lab.paper_pos.z, 4)
                bpy.context.scene.render.filepath = str(args.root / f"still_{index:03d}_{step_idx}.jpg")
                bpy.ops.render.render(write_still=True)
            print("PREVIEW", json.dumps({"index": index, "style": lab.style, "camera": cam_type, "frames": frames, **metrics}), flush=True)
            continue

        if (args.root / f"{args.prefix}{index:03d}" / "info.json").exists():
            continue
        info = make_video(index, args.root, args.seed, args.prefix)
        print("VIDEO", json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
