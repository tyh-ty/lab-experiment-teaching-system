"""Simulated simple-pendulum experiment videos rendered with Blender (EEVEE), for training the action model.

A rigged human (Blender Studio "Human Base Meshes", CC0) stands behind a table with an iron stand and a pendulum
and performs the five steps of the real dataset (measure bob diameter with a caliper, measure the length with a
ruler, release the bob, time the swings with a phone, record the result). Everything that is not the action is
randomised per video: camera (tripod or handheld, distance, height, focal length, framing), sky / lighting,
ground, background clutter, table, stand, string length, person (body, height, clothes, skin, hair, facing),
props, step durations, order of the two measurements, and how the record is written (paper or phone).

Output per video: <root>/<id>/frames_5fps/frame_%06d.jpg and action_segments.csv in the real dataset's format.

  blender -b --factory-startup -P blender_pendulum_scene.py -- --root <dir> --start 0 --count 10 --seed 1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_pendulum_motion as motion  # noqa: E402

FPS = 5
WIDTH, HEIGHT = 854, 480
G = 9.81
STEPS = ("测量摆球直径", "测量摆长", "释放摆球", "测量周期", "读取结果并收尾")
DURATIONS = {"测量摆球直径": (4, 10), "测量摆长": (6, 15), "释放摆球": (2.5, 4.5), "测量周期": (20, 50),
             "读取结果并收尾": (5, 14)}
HUMAN_BLEND = Path("D:/project_20260718_102644/tools/human-base-meshes/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend")
BODY_NAMES = ("GEO-body_female_realistic", "GEO-body_male_realistic")
SKINS = [(0.93, 0.76, 0.64), (0.85, 0.66, 0.52), (0.72, 0.53, 0.40), (0.55, 0.38, 0.27), (0.98, 0.84, 0.74)]
HAIR = [(0.03, 0.02, 0.02), (0.08, 0.05, 0.03), (0.18, 0.11, 0.06), (0.35, 0.25, 0.15)]


# ---------------------------------------------------------------- helpers

def rgb(rng: random.Random, low: float = 0.05, high: float = 0.95) -> tuple:
    return (rng.uniform(low, high), rng.uniform(low, high), rng.uniform(low, high))


def material(name: str, color, roughness: float = 0.6, metallic: float = 0.0, noise: float = 0.0,
             noise_scale: float = 40.0, attribute: str | None = None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if attribute:
        attr = nodes.new("ShaderNodeAttribute")
        attr.attribute_name = attribute
        base = attr.outputs["Color"]
    else:
        rgbnode = nodes.new("ShaderNodeRGB")
        rgbnode.outputs[0].default_value = (*color, 1.0)
        base = rgbnode.outputs[0]
    if noise > 0:
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise_scale
        tex.inputs["Detail"].default_value = 8.0
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = noise
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.55, 0.55, 0.55, 1)
        ramp.color_ramp.elements[1].color = (1.25, 1.25, 1.25, 1)
        links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        links.new(base, mix.inputs[6])
        links.new(ramp.outputs["Color"], mix.inputs[7])
        base = mix.outputs[2]
    links.new(base, bsdf.inputs["Base Color"])
    return mat


def add_box(name: str, size, location, mat, rotation=(0, 0, 0), parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location, rotation=rotation)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_cylinder(name: str, radius: float, depth: float, location, mat, rotation=(0, 0, 0), vertices: int = 24,
                 parent=None):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=location, rotation=rotation,
                                        vertices=vertices)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_sphere(name: str, radius: float, location, mat, parent=None):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=location, segments=32, ring_count=16)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    if parent:
        obj.parent = parent
    return obj


def empty(name: str, location=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def key(obj, frame: int, location=None, rotation=None, hide: bool | None = None) -> None:
    if location is not None:
        obj.location = location
        obj.keyframe_insert("location", frame=frame)
    if rotation is not None:
        obj.rotation_euler = rotation
        obj.keyframe_insert("rotation_euler", frame=frame)
    if hide is not None:
        obj.hide_render = hide
        obj.keyframe_insert("hide_render", frame=frame)


# ---------------------------------------------------------------- world

def setup_world(rng: random.Random) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = nodes["Background"]
    folder = Path(bpy.utils.system_resource("DATAFILES", path="studiolights/world"))
    hdris = sorted(p for p in folder.glob("*.exr") if "night" not in p.name)
    env = nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(rng.choice(hdris)))
    mapping, coord = nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeTexCoord")
    mapping.inputs["Rotation"].default_value = (0, 0, rng.uniform(0, 2 * math.pi))
    links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    links.new(env.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = rng.uniform(0.6, 1.6)
    bpy.ops.object.light_add(type="SUN", rotation=(rng.uniform(0.3, 1.1), 0, rng.uniform(0, 2 * math.pi)))
    sun = bpy.context.active_object
    sun.data.energy = rng.uniform(1.5, 5.0)
    sun.data.angle = math.radians(rng.uniform(0.5, 8))
    sun.data.color = (1.0, rng.uniform(0.88, 1.0), rng.uniform(0.75, 1.0))


def setup_ground(rng: random.Random) -> None:
    kind = rng.choice(("grass", "paving", "floor", "asphalt"))
    colors = {"grass": (0.18, 0.28, 0.10), "paving": (0.45, 0.42, 0.38), "floor": (0.62, 0.58, 0.52),
              "asphalt": (0.20, 0.20, 0.21)}
    base = tuple(min(1, max(0, c * rng.uniform(0.7, 1.3))) for c in colors[kind])
    mat = material("ground", base, roughness=0.9, noise=rng.uniform(0.4, 0.9), noise_scale=rng.uniform(3, 30))
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, 0))
    bpy.context.active_object.data.materials.append(mat)
    if rng.random() < 0.5:  # leaves / dirt patches
        patch = material("patch", rgb(rng, 0.15, 0.6), roughness=0.95, noise=0.8, noise_scale=60)
        for _ in range(rng.randint(3, 10)):
            add_box("patch", (rng.uniform(0.5, 3), rng.uniform(0.5, 3), 0.002),
                    (rng.uniform(-6, 6), rng.uniform(-2, 10), 0.001), patch, rotation=(0, 0, rng.uniform(0, 3)))


def setup_clutter(rng: random.Random) -> None:
    """A few muted objects (trunks, benches, parked cars, posts) 5-18 m away; the HDRI is the real background."""
    muted = lambda: tuple(rng.uniform(0.08, 0.5) * c for c in (1.0, rng.uniform(0.85, 1.1), rng.uniform(0.8, 1.1)))  # noqa: E731
    for index in range(rng.randint(0, 7)):
        x, y = rng.uniform(-8, 8), rng.uniform(5, 18)
        kind = rng.random()
        if kind < 0.45:  # tree trunk, often white-painted at the bottom in parks
            height = rng.uniform(3, 7)
            trunk = material(f"trunk{index}", muted(), roughness=0.95, noise=0.7, noise_scale=20)
            add_cylinder("trunk", rng.uniform(0.08, 0.18), height, (x, y, height / 2), trunk, vertices=12)
            if rng.random() < 0.5:
                add_cylinder("paint", rng.uniform(0.1, 0.2), 1.0, (x, y, 0.5), material(f"paint{index}", (0.85, 0.85, 0.82)),
                             vertices=12)
        elif kind < 0.75:  # parked car / bench
            add_box("block", (rng.uniform(1.5, 4.5), rng.uniform(0.5, 1.8), rng.uniform(0.45, 1.4)), (x, y, 0.55),
                    material(f"block{index}", muted() if rng.random() < 0.6 else (0.8, 0.8, 0.82),
                             roughness=rng.uniform(0.2, 0.7), metallic=0.4, noise=0.15),
                    rotation=(0, 0, rng.uniform(-0.3, 0.3)))
        else:  # post / lamp
            add_cylinder("pole", rng.uniform(0.03, 0.08), rng.uniform(1, 3.5), (x, y, 1.0),
                         material(f"pole{index}", muted(), metallic=0.5), vertices=12)


# ---------------------------------------------------------------- lab setup

class Lab:
    """Table, stand, pendulum and props; positions in world metres, table centre at the origin."""

    def __init__(self, rng: random.Random) -> None:
        self.table_h = rng.uniform(0.72, 0.85)
        self.table_size = (rng.uniform(0.8, 1.5), rng.uniform(0.5, 0.85))
        kind = rng.choice(("granite", "wood", "white", "lab"))
        colors = {"granite": (0.62, 0.62, 0.60), "wood": (0.45, 0.30, 0.17), "white": (0.85, 0.85, 0.83),
                  "lab": (0.15, 0.16, 0.18)}
        top = material("table", tuple(c * rng.uniform(0.85, 1.1) for c in colors[kind]), roughness=0.7,
                       noise=0.6 if kind == "granite" else 0.3, noise_scale=120 if kind == "granite" else 10)
        thick = rng.uniform(0.03, 0.12)
        add_box("table", (*self.table_size, thick), (0, 0, self.table_h - thick / 2), top)
        legs = material("legs", rgb(rng, 0.1, 0.8), metallic=rng.random() < 0.5)
        if rng.random() < 0.5:  # pedestal block like stone tables
            add_box("pedestal", (self.table_size[0] * 0.5, self.table_size[1] * 0.5, self.table_h - thick),
                    (0, 0, (self.table_h - thick) / 2), top)
        else:
            for sx in (-1, 1):
                for sy in (-1, 1):
                    add_box("leg", (0.05, 0.05, self.table_h - thick),
                            (sx * (self.table_size[0] / 2 - 0.06), sy * (self.table_size[1] / 2 - 0.06),
                             (self.table_h - thick) / 2), legs)
        black = material("iron", (0.03, 0.03, 0.035), roughness=0.4, metallic=0.6)
        steel = material("steel", (0.75, 0.75, 0.77), roughness=0.25, metallic=1.0)
        self.length = rng.uniform(0.35, 0.65)
        self.base_xy = (rng.uniform(-0.25, 0.25), rng.uniform(-0.12, 0.12))
        rod_h = self.length + rng.uniform(0.08, 0.18)
        bx, by = self.base_xy
        add_box("base", (rng.uniform(0.16, 0.25), rng.uniform(0.10, 0.16), 0.018), (bx, by, self.table_h + 0.009), black)
        rod_x = bx + rng.choice((-1, 1)) * 0.06
        add_cylinder("rod", 0.0055, rod_h, (rod_x, by, self.table_h + rod_h / 2), steel)
        arm = rng.uniform(0.10, 0.18)
        side = 1 if rod_x < bx else -1
        add_cylinder("arm", 0.005, arm, (rod_x + side * arm / 2, by, self.table_h + rod_h - 0.02), steel,
                     rotation=(0, math.pi / 2, 0))
        add_box("clamp", (0.025, 0.02, 0.03), (rod_x, by, self.table_h + rod_h - 0.02), black)
        self.pivot = Vector((rod_x + side * (arm - 0.01), by, self.table_h + rod_h - 0.025))
        self.swing = empty("swing", self.pivot)
        self.swing.rotation_mode = "XYZ"
        self.plane = rng.uniform(-0.5, 0.5) + (math.pi / 2 if rng.random() < 0.3 else 0)  # swing direction about z
        string = material("string", rgb(rng, 0.6, 1.0), roughness=0.9)
        add_cylinder("string", 0.0007, self.length, (0, 0, -self.length / 2), string, vertices=6, parent=self.swing)
        self.bob_r = rng.uniform(0.009, 0.016)
        bob_mat = steel if rng.random() < 0.7 else material("bob", rgb(rng), roughness=0.3, metallic=0.8)
        add_sphere("bob", self.bob_r, (0, 0, -self.length - self.bob_r), bob_mat, parent=self.swing)
        self.props = self._props(rng, steel, black)

    def bob_at(self, angle: float) -> Vector:
        d = self.length + self.bob_r
        direction = Vector((math.cos(self.plane), math.sin(self.plane), 0))
        return self.pivot + direction * (d * math.sin(angle)) + Vector((0, 0, -d * math.cos(angle)))

    def swing_key(self, frame: int, angle: float) -> None:
        # rotation about the horizontal axis perpendicular to the swing direction
        axis = Vector((-math.sin(self.plane), math.cos(self.plane), 0))
        rot = Matrix.Rotation(-angle, 4, axis).to_euler("XYZ")
        key(self.swing, frame, rotation=rot)

    def swing_point(self, frame: int, bob: Vector) -> None:
        """Rotate the string so the bob sits at `bob` (string taut)."""
        rot = (bob - self.pivot).to_track_quat("-Z", "Y").to_euler("XYZ")
        key(self.swing, frame, rotation=rot)

    def _props(self, rng: random.Random, steel, black) -> dict:
        props = {}
        caliper = empty("caliper")
        add_box("cal_bar", (0.20, 0.016, 0.004), (0.06, 0, 0), steel, parent=caliper)
        add_box("cal_jaw_fixed", (0.006, 0.05, 0.005), (-0.035, -0.02, 0), steel, parent=caliper)
        add_box("cal_slider", (0.04, 0.024, 0.008), (0.02, 0.0, 0.002), steel, parent=caliper)
        add_box("cal_jaw_move", (0.006, 0.05, 0.005), (0.0, -0.02, 0), steel, parent=caliper)
        props["caliper"] = caliper
        ruler = empty("ruler")
        ruler_mat = material("ruler", rgb(rng, 0.6, 1.0) if rng.random() < 0.7 else (0.95, 0.85, 0.1), roughness=0.4)
        add_box("ruler_body", (0.03, 0.003, self.length + 0.15), (0, 0, 0), ruler_mat, parent=ruler)
        tick = material("tick", (0.05, 0.05, 0.05))
        for k in range(int((self.length + 0.12) * 20)):
            add_box("tick", (0.012 if k % 2 else 0.02, 0.0005, 0.0012),
                    (-0.008, -0.0018, -(self.length + 0.12) / 2 + k * 0.05), tick, parent=ruler)
        props["ruler"] = ruler
        phone = empty("phone")
        body = material("phone_body", rgb(rng, 0.02, 0.6), roughness=0.3, metallic=0.4)
        add_box("phone_body", (0.072, 0.155, 0.008), (0, 0, 0), body, parent=phone)
        screen = bpy.data.materials.new("screen")
        screen.use_nodes = True
        emit = screen.node_tree.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = (*rgb(rng, 0.3, 1.0), 1)
        emit.inputs["Strength"].default_value = rng.uniform(0.5, 2.5)
        screen.node_tree.links.new(emit.outputs[0], screen.node_tree.nodes["Material Output"].inputs[0])
        add_box("phone_screen", (0.066, 0.145, 0.001), (0, 0, 0.0045), screen, parent=phone)
        props["phone"] = phone
        paper = empty("paper")
        add_box("paper_sheet", (0.21, 0.28, 0.002), (0, 0, 0), material("paper", (0.92, 0.92, 0.9), roughness=0.9),
                parent=paper)
        props["paper"] = paper
        pen = empty("pen")
        add_cylinder("pen_body", 0.005, 0.14, (0, 0, 0.07), material("pen", rgb(rng, 0.02, 0.8), roughness=0.4),
                     parent=pen)
        props["pen"] = pen
        if rng.random() < 0.7:  # tablet / extra phone lying on the table, like the real recordings
            add_box("tablet", (rng.uniform(0.15, 0.25), rng.uniform(0.2, 0.3), 0.008),
                    (rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2), self.table_h + 0.004), black,
                    rotation=(0, 0, rng.uniform(-0.3, 0.3)))
        return props


# ---------------------------------------------------------------- person

class Person:
    """Human base mesh with a simple armature, arm IK to hand targets and a bendable spine."""

    def __init__(self, rng: random.Random, lab: Lab) -> None:
        with bpy.data.libraries.load(str(HUMAN_BLEND), link=False) as (src, dst):
            available = [n for n in BODY_NAMES if n in src.objects]
            if not available:
                raise RuntimeError(f"No body mesh among {BODY_NAMES} in {HUMAN_BLEND}: {list(src.objects)[:40]}")
            dst.objects = [rng.choice(available)]
        body = dst.objects[0]
        bpy.context.scene.collection.objects.link(body)
        bpy.context.view_layer.objects.active = body
        body.select_set(True)
        for modifier in list(body.modifiers):  # bake subdivision / mirror etc. so weights see the final mesh
            if modifier.type in ("SUBSURF", "MULTIRES"):
                body.modifiers.remove(modifier)
            else:
                bpy.ops.object.modifier_apply(modifier=modifier.name)
        body.parent = None
        body.matrix_world = Matrix.Identity(4)
        verts = [v.co.copy() for v in body.data.vertices]
        zmin, zmax = min(v.z for v in verts), max(v.z for v in verts)
        scale = rng.uniform(1.55, 1.85) / (zmax - zmin)
        for v in body.data.vertices:
            v.co = (v.co - Vector((0, 0, zmin))) * scale
        body.data.update()
        self.body = body
        self.height = (zmax - zmin) * scale
        self.joints = self._joints()
        self.rig = self._armature()
        self._bind()
        self._dress(rng)
        # stand behind the table, facing the camera side (-y), sometimes turned or off to one side
        self.place = Vector((lab.base_xy[0] + rng.uniform(-0.25, 0.25), lab.table_size[1] / 2 + rng.uniform(0.18, 0.35), 0))
        self.facing = math.pi + rng.uniform(-0.6, 0.6)
        self.rig.location = self.place
        self.rig.rotation_euler = (0, 0, self.facing + math.pi)  # mesh faces -y in rest pose

    def _joints(self) -> dict:
        h = self.height
        verts = [v.co for v in self.body.data.vertices]
        right = [v for v in verts if v.x < -0.05 * h]
        hand = min(right, key=lambda v: v.z)  # lowest point of the right arm side, approximately the fingertips
        reach = max(right, key=lambda v: -v.x)
        tip = hand if abs(hand.x) > 0.2 * h else reach
        j = {"hips": Vector((0, 0, 0.53 * h)), "spine": Vector((0, 0, 0.62 * h)), "chest": Vector((0, 0, 0.72 * h)),
             "neck": Vector((0, 0, 0.84 * h)), "head": Vector((0, 0, 0.88 * h)), "top": Vector((0, 0, 1.0 * h))}
        shoulder = Vector((-0.115 * h, 0, 0.815 * h))
        wrist = shoulder + (tip - shoulder) * 0.87
        elbow = shoulder + (wrist - shoulder) * 0.5 + Vector((0, 0.01 * h, 0))
        for side, sign in (("R", 1), ("L", -1)):
            mirror = Vector((sign, 1, 1))
            j[f"shoulder.{side}"] = Vector((-0.03 * h * sign, 0, 0.81 * h))
            j[f"upper.{side}"] = shoulder * 1 if sign == 1 else Vector((-shoulder.x, shoulder.y, shoulder.z))
            j[f"elbow.{side}"] = elbow if sign == 1 else Vector((-elbow.x, elbow.y, elbow.z))
            j[f"wrist.{side}"] = wrist if sign == 1 else Vector((-wrist.x, wrist.y, wrist.z))
            j[f"tip.{side}"] = tip if sign == 1 else Vector((-tip.x, tip.y, tip.z))
            j[f"hip.{side}"] = Vector((-0.09 * h * sign, 0, 0.5 * h))
            j[f"knee.{side}"] = Vector((-0.09 * h * sign, 0, 0.28 * h))
            j[f"ankle.{side}"] = Vector((-0.09 * h * sign, 0, 0.045 * h))
            del mirror
        return j

    def _armature(self):
        bpy.ops.object.armature_add(enter_editmode=True, location=(0, 0, 0))
        rig = bpy.context.active_object
        rig.name = "rig"
        arm = rig.data
        for bone in list(arm.edit_bones):
            arm.edit_bones.remove(bone)
        j = self.joints

        def bone(name, head, tail, parent=None, connect=False):
            b = arm.edit_bones.new(name)
            b.head, b.tail = head, tail
            if parent:
                b.parent = arm.edit_bones[parent]
                b.use_connect = connect
            return b

        bone("hips", j["hips"], j["spine"])
        bone("spine", j["spine"], j["chest"], "hips", True)
        bone("chest", j["chest"], j["neck"], "spine", True)
        bone("neck", j["neck"], j["head"], "chest", True)
        bone("head", j["head"], j["top"], "neck", True)
        for s in ("L", "R"):
            bone(f"shoulder.{s}", j[f"shoulder.{s}"], j[f"upper.{s}"], "chest")
            bone(f"upperarm.{s}", j[f"upper.{s}"], j[f"elbow.{s}"], f"shoulder.{s}", True)
            bone(f"forearm.{s}", j[f"elbow.{s}"], j[f"wrist.{s}"], f"upperarm.{s}", True)
            bone(f"hand.{s}", j[f"wrist.{s}"], j[f"tip.{s}"], f"forearm.{s}", True)
            bone(f"thigh.{s}", j[f"hip.{s}"], j[f"knee.{s}"], "hips")
            bone(f"shin.{s}", j[f"knee.{s}"], j[f"ankle.{s}"], f"thigh.{s}", True)
        bpy.ops.object.mode_set(mode="POSE")
        self.targets = {}
        for s in ("L", "R"):
            target, pole = empty(f"ik.{s}"), empty(f"pole.{s}")
            constraint = rig.pose.bones[f"forearm.{s}"].constraints.new("IK")
            constraint.target, constraint.pole_target = target, pole
            constraint.chain_count = 2
            constraint.pole_angle = math.radians(-90)
            self.targets[s] = (target, pole)
        for name in ("hips", "spine", "chest", "neck", "head"):
            rig.pose.bones[name].rotation_mode = "XYZ"
        bpy.ops.object.mode_set(mode="OBJECT")
        return rig

    def _bind(self) -> None:
        bpy.ops.object.select_all(action="DESELECT")
        self.body.select_set(True)
        self.rig.select_set(True)
        bpy.context.view_layer.objects.active = self.rig
        try:
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        except RuntimeError:
            bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")
        if not any(len(v.groups) for v in self.body.data.vertices[:2000]):
            raise RuntimeError("Automatic weights produced no vertex groups")

    def _dress(self, rng: random.Random) -> None:
        """Vertex colours from the strongest bone: skin on head and hands, a top on the trunk and arms, trousers."""
        mesh = self.body.data
        names = {g.index: g.name for g in self.body.vertex_groups}
        skin = rng.choice(SKINS)
        top = rgb(rng, 0.05, 0.95) if rng.random() < 0.6 else (rng.uniform(0.8, 0.95),) * 3
        trousers = rgb(rng, 0.02, 0.5)
        short_sleeves = rng.random() < 0.25
        attr = mesh.color_attributes.new("dress", "FLOAT_COLOR", "POINT")
        bare = set()
        for v in mesh.vertices:
            group = max(v.groups, key=lambda g: g.weight, default=None)
            name = names.get(group.group, "") if group else ""
            if name.startswith(("head", "hand")) or (name == "neck" and v.co.z > 0.86 * self.height):
                color = skin
                bare.add(v.index)
            elif name.startswith(("thigh", "shin")) or (name == "hips" and v.co.z < 0.56 * self.height):
                color = trousers if v.co.z > 0.05 * self.height else (0.05, 0.05, 0.05)
                if v.co.z <= 0.05 * self.height:
                    bare.add(v.index)
            elif short_sleeves and name.startswith("forearm"):
                color = skin
                bare.add(v.index)
            else:
                color = top
            attr.data[v.index].color = (*color, 1.0)
        self.body.data.materials.clear()
        self.body.data.materials.append(material("dress", (1, 1, 1), roughness=0.8, noise=0.25, noise_scale=150,
                                                 attribute="dress"))
        for poly in mesh.polygons:
            poly.use_smooth = True
        self._clothes(rng, bare)
        head = self.joints["top"]
        hair = add_sphere("hair", 0.105 * self.height / 1.7, head + Vector((0, 0.012, -0.055)) * (self.height / 1.7),
                          material("hair", rng.choice(HAIR), roughness=0.7, noise=0.5, noise_scale=300))
        hair.scale = (0.98, 1.05, 0.9 if rng.random() < 0.6 else 1.25)
        hair.parent = self.rig
        hair.parent_type = "BONE"
        hair.parent_bone = "head"
        hair.matrix_world = Matrix.Translation(hair.location)

    def _clothes(self, rng: random.Random, bare: set) -> None:
        """Loose clothing: a copy of the clothed part of the body pushed out along the normals with a wrinkle
        texture, deformed by the same armature (hoodies and trousers instead of a skin-tight mannequin)."""
        import bmesh
        shell = self.body.copy()
        shell.data = self.body.data.copy()
        shell.name = "clothes"
        bpy.context.scene.collection.objects.link(shell)
        bm = bmesh.new()
        bm.from_mesh(shell.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in bare], context="VERTS")
        bm.to_mesh(shell.data)
        bm.free()
        wrinkles = bpy.data.textures.new("wrinkles", "CLOUDS")
        wrinkles.noise_scale = rng.uniform(0.04, 0.12)
        loose = shell.modifiers.new("loose", "DISPLACE")
        loose.texture = wrinkles
        loose.texture_coords = "LOCAL"
        loose.mid_level = -1.0  # (texture + 1) * strength: always outwards, uneven like fabric
        loose.strength = rng.uniform(0.008, 0.018)
        shell.modifiers.move(len(shell.modifiers) - 1, 0)

    def world(self, local: Vector) -> Vector:
        """Person-local point (x right of the person, y forward, z up) to world."""
        return self.place + Matrix.Rotation(self.facing - math.pi, 3, "Z") @ Vector((-local.x, -local.y, local.z))

    def key_pose(self, frame: int, left: Vector, right: Vector, lean: float, look_down: float) -> None:
        h = self.height
        # left / right are the person's own hands; in person-local coordinates (world(), person_offset()) +x is the
        # person's right. The poles hang low and behind so the elbows point down.
        for side, point in (("L", left), ("R", right)):
            target, pole = self.targets[side]
            key(target, frame, location=point)
            out = 0.3 if side == "R" else -0.3
            key(pole, frame, location=self.world(Vector((out * h, -0.2 * h, 0.3 * h))))
        bones = self.rig.pose.bones
        spine = min(lean, 1.2)
        for name, share in (("hips", 0.15), ("spine", 0.45), ("chest", 0.4)):
            bones[name].rotation_euler = Euler((spine * share, 0, 0))
            bones[name].keyframe_insert("rotation_euler", frame=frame)
        for name, share in (("neck", 0.5), ("head", 0.5)):
            bones[name].rotation_euler = Euler((look_down * share, 0, 0))
            bones[name].keyframe_insert("rotation_euler", frame=frame)


# ---------------------------------------------------------------- choreography

def plan_steps(rng: random.Random) -> tuple[list, float]:
    order = list(STEPS)
    if rng.random() < 0.3:
        order[0], order[1] = order[1], order[0]
    plan, clock = [], rng.uniform(0.5, 2.0)
    for step in order:
        duration = rng.uniform(*DURATIONS[step])
        plan.append((step, clock, clock + duration))
        clock += duration + rng.uniform(0.3, 2.0)
    return plan, clock + 1.0


def animate(rng: random.Random, lab: Lab, person: Person, plan: list, total: float) -> int:
    frames = int(total * FPS)
    props = lab.props
    h = person.height
    rest_l = person.world(Vector((-0.2 * h, 0.05 * h, 0.5 * h)))
    rest_r = person.world(Vector((0.2 * h, 0.05 * h, 0.5 * h)))
    on_table = lab.table_h + 0.012
    amplitude = rng.uniform(0.12, 0.3)
    release = next(p for p in plan if p[0] == "释放摆球")
    observe_start = next(p for p in plan if p[0] == "测量周期")[1]
    release_at = 0.55
    swing_offset = (1 - release_at) * (release[2] - release[1])
    omega = math.sqrt(G / lab.length)
    # the real operators always type the result into a phone: head bowed with the phone at the waist, bent over a
    # phone lying on the table, or holding it up at the chest; paper is kept as a rare variant
    record_style = rng.choices(("waist", "table", "chest", "paper"), weights=(5, 3, 1, 1))[0]
    record_bow = rng.uniform(0.8, 1.15)
    # how the phone is held while timing, as in the real recordings: arms hanging with the phone at the thigh,
    # one hand at the waist, or both hands in front of the chest
    timing_hold = rng.choice(("down", "down", "waist", "chest"))
    hang_l = person.world(Vector((-0.14 * h, 0.03 * h, 0.45 * h)))
    hang_r = person.world(Vector((0.14 * h, 0.03 * h, 0.45 * h)))
    lean_scale = rng.uniform(0.3, 0.8)  # real operators mostly stay upright and bend a little
    left_phone = person.world(Vector((-0.1 * h, 0.2 * h, rng.uniform(0.56, 0.68) * h)))
    paper_at = Vector((lab.base_xy[0] + rng.choice((-1, 1)) * rng.uniform(0.2, 0.4), rng.uniform(-0.1, 0.15), on_table))
    phone_rest = Vector((lab.base_xy[0] + rng.uniform(-0.45, 0.45), rng.uniform(-0.2, 0.2), on_table + 0.004))
    if record_style == "table":  # within reach on the operator's side of the table
        phone_rest = Vector((person.place.x + rng.uniform(-0.15, 0.15), lab.table_size[1] / 2 - rng.uniform(0.08, 0.2),
                             on_table + 0.004))
    caliper_rest = Vector((lab.base_xy[0] + rng.uniform(-0.45, 0.45), rng.uniform(-0.25, 0.25), on_table + 0.003))
    ruler_rest = Vector((lab.base_xy[0] + rng.uniform(-0.45, 0.45), rng.uniform(-0.25, 0.25), on_table + 0.002))
    flat = Euler((0, 0, rng.uniform(0, 3.14)))
    t_wobble = rng.uniform(0, 10)
    for frame in range(frames):
        t = frame / FPS
        wig = Vector((0.01 * math.sin(7 * t + t_wobble), 0.006 * math.sin(11 * t), 0.008 * math.sin(5 * t + 1)))
        active = next((p for p in plan if p[1] <= t < p[2]), None)
        step = active[0] if active else "ready"
        phase = (t - active[1]) / (active[2] - active[1]) if active else 0.0
        angle = 0.0
        if t >= observe_start or (step == "释放摆球" and phase >= release_at):
            since = (t - release[1] - release_at * (release[2] - release[1])) if t < observe_start \
                else swing_offset + t - observe_start
            angle = amplitude * math.exp(-0.01 * max(0, since)) * math.cos(omega * max(0, since))
        left, right = (hang_l, hang_r) if timing_hold == "down" else (rest_l, rest_r)
        left, right, lean, look = left + wig, right - wig, 0.05, 0.15
        visible = {"caliper": (caliper_rest, flat), "ruler": (ruler_rest, Euler((math.pi / 2, 0, flat.z))),
                   "phone": (phone_rest, flat), "pen": (paper_at + Vector((0.05, 0.08, 0.005)), Euler((math.pi / 2, 0, 0.4))),
                   "paper": (paper_at, flat)}
        bob = lab.bob_at(0.0)
        if step == "测量摆球直径":
            jaw = 0.002 + 0.015 * (1 - phase)
            right = bob + person_offset(person, 0.07, 0.0, 0.0) + wig * 0.3
            left = bob + person_offset(person, -0.05, 0.02, 0.02) + wig * 0.5
            facing = Euler((0, 0, person.facing - math.pi))
            visible["caliper"] = (bob + person_offset(person, 0.035 + jaw, -0.0, 0.01), facing)
            lean, look = lean_to(person, bob.z) * lean_scale, 0.6
        elif step == "测量摆长":
            mid = (lab.pivot + bob) / 2
            left = lab.pivot + person_offset(person, 0.0, 0.03, 0.02) + wig * 0.5
            right = bob + person_offset(person, 0.0, 0.03, 0.0) + wig
            visible["ruler"] = (mid + person_offset(person, 0.02, 0.0, 0.0), Euler((0, 0, person.facing - math.pi)))
            lean, look = lean_to(person, mid.z) * 0.7 * lean_scale, 0.45 + 0.2 * math.sin(t)
        elif step == "释放摆球":
            pull = amplitude * min(1.0, phase / 0.25) if phase < release_at else angle
            if phase < release_at:
                right = lab.bob_at(pull) + person_offset(person, 0.02, 0.0, 0.01)
            else:
                k = min(1.0, (phase - release_at) * 3)  # let go, then both hands on the phone to start the timer
                right = lab.bob_at(amplitude) * (1 - k) + (left_phone + person_offset(person, 0.07, 0, 0)) * k
            left = left_phone + wig
            visible["phone"] = (left + person_offset(person, 0.035 if phase >= release_at else 0, 0, 0.02),
                                Euler((1.1, 0, person.facing - math.pi)))
            lean, look = lean_to(person, bob.z) * 0.5 * lean_scale, 0.45 if phase < release_at else 0.7
        elif step == "测量周期":
            if timing_hold == "down":
                left, right = hang_l + wig * 0.3, hang_r - wig * 0.3
                visible["phone"] = (right + Vector((0, 0, -0.05)), Euler((math.pi / 2, 0, person.facing - math.pi / 2)))
            elif timing_hold == "waist":
                right = person.world(Vector((0.06 * h, 0.16 * h, 0.56 * h))) + wig * 0.4
                left = hang_l + wig * 0.3
                visible["phone"] = (right + Vector((0, 0, 0.02)), Euler((0.7, 0, person.facing - math.pi)))
            else:
                left = person.world(Vector((-0.05 * h, 0.2 * h, 0.66 * h))) + wig * 0.4
                right = left + person_offset(person, 0.07, 0.0, 0.0)
                visible["phone"] = (left + person_offset(person, 0.035, 0, 0.02), Euler((1.0, 0, person.facing - math.pi)))
            lean, look = 0.03, 0.25 + 0.15 * math.sin(0.4 * t)
        elif step == "读取结果并收尾":
            tap = Vector((0, 0, 0.012 * max(0.0, math.sin(9 * t))))
            if record_style in ("waist", "chest"):
                z = 0.56 if record_style == "waist" else 0.66
                left = person.world(Vector((-0.04 * h, 0.17 * h, z * h))) + wig * 0.3
                right = left + person_offset(person, 0.07, 0.0, 0.0) + tap
                visible["phone"] = (left + person_offset(person, 0.035, 0, 0.02), Euler((0.6, 0, person.facing - math.pi)))
                lean, look = 0.08 + 0.15 * (record_style == "waist"), record_bow
            elif record_style == "table":
                spot = phone_rest
                left = spot + person_offset(person, -0.06, 0.0, 0.03) + wig * 0.2
                right = spot + person_offset(person, 0.0, 0.02, 0.04) + tap
                visible["phone"] = (spot, flat)
                lean, look = lean_to(person, on_table) * 0.9, record_bow
            else:
                pen = paper_at + Vector((0.04 * math.sin(3 * t), 0.03 * math.sin(1.3 * t), 0.02))
                right = pen + Vector((0, 0, 0.06))
                left = paper_at + person_offset(person, -0.12, 0.0, 0.02)
                visible["pen"] = (pen, Euler((0.5, 0, 0.3)))
                lean, look = lean_to(person, on_table) * 0.9, 0.8
        person.key_pose(frame, left, right, lean, look)
        lab.swing_key(frame, angle)
        for name, (where, rotation) in visible.items():
            key(props[name], frame, location=where, rotation=rotation)
    return frames


def person_offset(person: Person, x: float, y: float, z: float) -> Vector:
    """Offset in the person's frame (x to the person's right, y towards the person) in world axes."""
    return Matrix.Rotation(person.facing - math.pi, 3, "Z") @ Vector((-x, y, z))


def lean_to(person: Person, z: float) -> float:
    """Forward bend (radians) needed to bring the hands down to height z."""
    reach = 0.5 * person.height
    return max(0.0, min(1.2, (reach - z) / (0.4 * person.height) + 0.25))


# ---------------------------------------------------------------- camera / render

def setup_camera(rng: random.Random, lab: Lab, person: Person, frames: int) -> None:
    distance = rng.uniform(1.1, 2.0)
    yaw = rng.uniform(-0.7, 0.7)
    focus = Vector((lab.pivot.x * 0.5 + person.place.x * 0.5, 0.1, rng.uniform(lab.table_h + 0.05, lab.table_h + 0.55)))
    position = focus + Vector((math.sin(yaw) * distance, -math.cos(yaw) * distance, rng.uniform(-0.1, 0.5)))
    bpy.ops.object.camera_add(location=position)
    camera = bpy.context.active_object
    camera.data.lens = rng.uniform(22, 34)
    camera.data.sensor_width = 36
    direction = focus - position
    base = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = camera
    handheld = rng.random() < 0.5
    shake, drift = Vector((0, 0, 0)), Vector((0, 0, 0))
    for frame in range(frames):
        if handheld:
            shake = shake * 0.8 + Vector((rng.gauss(0, 0.004), rng.gauss(0, 0.004), rng.gauss(0, 0.004)))
            drift = drift * 0.98 + Vector((rng.gauss(0, 0.002), rng.gauss(0, 0.002), 0))
        key(camera, frame, location=position + drift, rotation=Euler((base.x + shake.x, base.y + shake.y * 0.3,
                                                                      base.z + shake.z)))


def setup_render(rng: random.Random, frames_dir: Path, frames: int) -> None:
    scene = bpy.context.scene
    if os.environ.get("PENDULUM_ENGINE", "eevee") == "cycles":  # headless servers without OpenGL / EGL
        scene.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                break
            except TypeError:
                continue
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type != "CPU"
        scene.cycles.device = "GPU"
        scene.cycles.samples = int(os.environ.get("PENDULUM_SAMPLES", "24"))
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.use_denoising = True
        if prefs.compute_device_type == "OPTIX":
            scene.cycles.denoiser = "OPTIX"
        bounces = int(os.environ.get("PENDULUM_BOUNCES", "4"))
        scene.cycles.max_bounces = bounces
        scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = min(bounces, 2)
        scene.cycles.transparent_max_bounces = 8  # hair cards need a few
        scene.render.use_persistent_data = True  # keep the scene on the GPU between frames
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = 16
    scene.render.resolution_x, scene.render.resolution_y = WIDTH, HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 0, frames - 1
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = rng.randint(70, 95)
    scene.render.filepath = str(frames_dir / "frame_######")
    scene.view_settings.view_transform = "AgX" if rng.random() < 0.6 else "Standard"
    scene.view_settings.exposure = rng.uniform(-0.6, 0.6)
    scene.render.film_transparent = False


def hand_boxes(person: Person, frames: int) -> list:
    """Per-frame normalized [x0, y0, x1, y1] around both hands (wrist to fingertips plus palm width), the format
    ml/extract_hand_boxes.py writes; only every second frame is filled, like the MediaPipe search, NaN elsewhere
    and when no hand is in view."""
    scene, camera = bpy.context.scene, bpy.context.scene.camera
    nan = [float("nan")] * 4
    boxes = []
    for frame in range(frames):
        if frame % 2:
            boxes.append(nan)
            continue
        scene.frame_set(frame)
        points = []
        if hasattr(person, "hand_segments"):
            segments = person.hand_segments()
        else:
            segments = [(person.rig.matrix_world @ person.rig.pose.bones[f"hand.{s}"].head,
                         person.rig.matrix_world @ person.rig.pose.bones[f"hand.{s}"].tail) for s in ("L", "R")]
        for head, tail in segments:
            width = (tail - head).length * 0.45
            for base in (head, (head + tail) / 2, tail * 1.15 - head * 0.15):
                for offset in (Vector((width, 0, 0)), Vector((-width, 0, 0)), Vector((0, width, 0)),
                               Vector((0, -width, 0)), Vector((0, 0, width)), Vector((0, 0, -width))):
                    co = world_to_camera_view(scene, camera, base + offset * 0.5)
                    if co.z > 0 and -0.05 <= co.x <= 1.05 and -0.05 <= co.y <= 1.05:
                        points.append((min(1, max(0, co.x)), min(1, max(0, 1 - co.y))))
        if len(points) < 4:
            boxes.append(nan)
            continue
        xs, ys = [q[0] for q in points], [q[1] for q in points]
        boxes.append([min(xs), min(ys), max(xs), max(ys)])
    return boxes


def build_scene(rng: random.Random, human: str):
    """World, lab, operator and animation. human = "makehuman" (MPFB character, smoothed choreography with props
    picked up and put back, gaze and finger grip) or "basemesh" (the earlier Blender Studio mannequin)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_world(rng)
    setup_ground(rng)
    setup_clutter(rng)
    lab = Lab(rng)
    plan, total = plan_steps(rng)
    if human == "makehuman":
        from blender_pendulum_human import Human
        person = Human(rng, lab)
        frames = motion.Choreographer(rng, lab, person, plan, total).run(key)
    else:
        person = Person(rng, lab)
        frames = animate(rng, lab, person, plan, total)
    setup_camera(rng, lab, person, frames)
    return lab, person, plan, total, frames


def make_video(index: int, root: Path, seed: int, prefix: str, human: str = "makehuman") -> dict:
    rng = random.Random(seed * 1000 + index)
    lab, person, plan, total, frames = build_scene(rng, human)
    video_id = f"{prefix}{index:03d}"
    frames_dir = root / video_id / "frames_5fps"
    frames_dir.mkdir(parents=True, exist_ok=True)
    setup_render(rng, frames_dir, frames)
    (root / video_id / "hand_boxes.json").write_text(json.dumps(hand_boxes(person, frames)), encoding="utf-8")
    bpy.ops.render.render(animation=True)
    with (root / video_id / "action_segments.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["segment_id", "start_s", "end_s", "start_frame", "end_frame", "source_start_s", "source_end_s",
                         "step_label", "action_label", "review_status"])
        for number, (step, start, end) in enumerate(plan, 1):
            writer.writerow([number, round(start, 2), round(end, 2), round(start * FPS), round(end * FPS) - 1,
                             round(start, 2), round(end, 2), step, step, "仿真自动生成标签"])
    info = {"id": video_id, "seconds": round(total, 1), "frames": frames, "length_m": round(lab.length, 3),
            "segments": [(s, round(a, 2), round(b, 2)) for s, a, b in plan]}
    (root / video_id / "info.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return info


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--prefix", default="b3d")
    parser.add_argument("--human", choices=("makehuman", "basemesh"), default="makehuman")
    parser.add_argument("--still", type=float, default=None, help="render one frame at this second per video (preview)")
    args = parser.parse_args(argv)
    for index in range(args.start, args.start + args.count):
        if args.still is not None:
            rng = random.Random(args.seed * 1000 + index)
            lab, person, plan, total, frames = build_scene(rng, args.human)
            setup_render(rng, args.root, frames)
            for step, start, end in plan:
                frame = int((start + (end - start) * 0.5) * FPS)
                bpy.context.scene.frame_set(frame)
                bpy.context.scene.render.filepath = str(args.root / f"still_{index:03d}_{STEPS.index(step)}.jpg")
                bpy.ops.render.render(write_still=True)
            continue
        if (args.root / f"{args.prefix}{index:03d}" / "info.json").exists():
            continue
        info = make_video(index, args.root, args.seed, args.prefix, args.human)
        print("VIDEO", json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
