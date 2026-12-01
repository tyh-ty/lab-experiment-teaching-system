"""MakeHuman character for blender_pendulum_scene.py (MPFB 2 extension + MakeHuman CC0 system assets).

A full human with skin textures, eyes, eyebrows, hair, clothes and shoes on the MakeHuman "game_engine" skeleton
(fingers included). Arms follow hand targets with IK, trunk / neck / head bend and turn, and the fingers curl by a
grip amount, so hands hold the caliper, ruler and phone instead of staying flat.

Setup (once): copy mpfb2/src/mpfb to <blender>/portable/extensions/user_default/mpfb and the system asset pack into
<blender>/portable/extensions/.user/user_default/mpfb/data (a "portable" folder next to blender.exe).
"""

from __future__ import annotations

import importlib
import math
import random

import bpy
from mathutils import Matrix, Quaternion, Vector

MPFB = "bl_ext.user_default.mpfb"
SUITS_LONG = ("male_casualsuit01", "male_casualsuit02", "male_casualsuit03", "male_casualsuit05", "female_sportsuit01",
              "female_elegantsuit01")
SUITS_SHORT = ("male_casualsuit04", "male_casualsuit06", "female_casualsuit01")
SHOES = ("shoes01", "shoes02", "shoes03", "shoes04", "shoes05", "shoes06")
HAIR_FEMALE = ("bob01", "braid01", "long01", "ponytail01", "short02")
HAIR_MALE = ("short01", "short02", "short03", "short04", "afro01")
FINGERS = ("index", "middle", "ring", "pinky")
CURL_AXIS = Vector((1, 0, 0))  # finger bones bend about their own x axis
CURL_SIGN = 1.0
TINTS = [(0.92, 0.85, 0.85), (0.9, 0.9, 0.9), (0.85, 0.88, 0.95), (0.3, 0.32, 0.36), (0.75, 0.8, 0.7),
         (0.95, 0.8, 0.85), (0.15, 0.15, 0.17), (0.6, 0.65, 0.75)]


def _service(name: str, cls: str):
    return getattr(importlib.import_module(f"{MPFB}.services.{name}"), cls)


def enable_mpfb() -> None:
    if MPFB not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module=MPFB)


def _asset(subdir: str, name: str, ext: str = "mhclo") -> str:
    path = _service("assetservice", "AssetService").find_asset_absolute_path(f"{name}.{ext}", asset_subdir=subdir)
    if not path:
        raise FileNotFoundError(f"MakeHuman asset {subdir}/{name}.{ext} not installed")
    return path


def _tint(obj, rng: random.Random) -> None:
    """Desaturate and recolour a clothing texture (plain light / dark hoodie-like colours as in the recordings)."""
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf or not bsdf.inputs["Base Color"].is_linked:
            continue
        source = bsdf.inputs["Base Color"].links[0].from_socket
        hsv = nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = rng.uniform(0.0, 0.25)
        hsv.inputs["Value"].default_value = rng.uniform(1.0, 1.5)
        mul = nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = 1.0
        mul.inputs[7].default_value = (*rng.choice(TINTS), 1)
        links.new(source, hsv.inputs["Color"])
        links.new(hsv.outputs["Color"], mul.inputs[6])
        links.new(mul.outputs[2], bsdf.inputs["Base Color"])


class Human:
    def __init__(self, rng: random.Random, lab) -> None:
        enable_mpfb()
        hs = _service("humanservice", "HumanService")
        ts = _service("targetservice", "TargetService")
        female = rng.random() < 0.5
        race = rng.choice(("asian", "asian", "asian", "caucasian", "african"))
        macro = ts.get_default_macro_info_dict()
        macro.update({"gender": rng.uniform(0.0, 0.15) if female else rng.uniform(0.85, 1.0),
                      "age": rng.uniform(0.42, 0.55), "muscle": rng.uniform(0.35, 0.65),
                      "weight": rng.uniform(0.35, 0.7), "height": rng.uniform(0.3, 0.8),
                      "proportions": rng.uniform(0.4, 0.8)})
        macro["race"] = {"asian": 0.05, "caucasian": 0.05, "african": 0.05}
        macro["race"][race] = 0.9
        self.body = hs.create_human(macro_detail_dict=macro)
        self.rig = hs.add_builtin_rig(self.body, "game_engine")
        skin = f"young_{race}_{'female' if female else 'male'}"
        hs.set_character_skin(_asset("skins", skin, "mhmat"), self.body, skin_type="MAKESKIN")
        for subdir, name, kind in (("eyes", "low-poly", "Eyes"), ("eyebrows", rng.choice(("eyebrow001", "eyebrow003", "eyebrow006")), "Eyebrows"),
                                   ("eyelashes", "eyelashes01", "Eyelashes")):
            try:
                hs.add_mhclo_asset(_asset(subdir, name), self.body, asset_type=kind)
            except FileNotFoundError:
                pass
        hair = hs.add_mhclo_asset(_asset("hair", rng.choice(HAIR_FEMALE if female else HAIR_MALE)), self.body, asset_type="Hair")
        del hair
        suit = rng.choice(SUITS_LONG) if rng.random() < 0.8 else rng.choice(SUITS_SHORT)
        clothes = hs.add_mhclo_asset(_asset("clothes", suit), self.body, asset_type="Clothes")
        if rng.random() < 0.5 and clothes is not None:
            _tint(clothes, rng)
        hs.add_mhclo_asset(_asset("clothes", rng.choice(SHOES)), self.body, asset_type="Clothes")
        bpy.context.view_layer.update()
        corners = [self.body.matrix_world @ Vector(c) for c in self.body.bound_box]
        self.height = max(c.z for c in corners) - min(c.z for c in corners)
        self.place = Vector((lab.base_xy[0] + rng.uniform(-0.25, 0.25), lab.table_size[1] / 2 + rng.uniform(0.12, 0.25), 0))
        self.facing = math.pi + rng.uniform(-0.5, 0.5)  # facing -y (towards the camera side) at pi
        self.rig.location = self.place
        self.rig.rotation_euler = (0, 0, self.facing - math.pi)
        bpy.context.view_layer.update()
        self._setup_pose()

    # ------------------------------------------------------------ frames
    def _rot(self) -> Matrix:
        return Matrix.Rotation(self.facing - math.pi, 3, "Z")

    def world(self, local: Vector) -> Vector:
        """Person-local point (x to the person's right, y forward, z up) to world."""
        return self.place + self._rot() @ Vector((-local.x, -local.y, local.z))

    def to_local(self, point: Vector) -> Vector:
        p = self._rot().inverted() @ (point - self.place)
        return Vector((-p.x, -p.y, p.z))

    def offset(self, x: float, y: float, z: float) -> Vector:
        """Person-local direction (x to the person's right, y towards the person) in world axes."""
        return self._rot() @ Vector((-x, y, z))

    # ------------------------------------------------------------ rig
    def _setup_pose(self) -> None:
        rig = self.rig
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="POSE")
        self.targets = {}
        for s in ("l", "r"):
            target, pole = bpy.data.objects.new(f"ik_{s}", None), bpy.data.objects.new(f"pole_{s}", None)
            for obj in (target, pole):
                bpy.context.scene.collection.objects.link(obj)
            c = rig.pose.bones[f"lowerarm_{s}"].constraints.new("IK")
            c.target, c.pole_target, c.chain_count, c.pole_angle = target, pole, 2, math.radians(-90)
            self.targets[s] = (target, pole)
        for pb in rig.pose.bones:
            pb.rotation_mode = "QUATERNION"
        bpy.ops.object.mode_set(mode="OBJECT")
        # rest-pose axes of the armature expressed in each bone's local frame, for bend / turn / curl rotations
        self.axes = {}
        for bone in rig.data.bones:
            inv = bone.matrix_local.to_3x3().inverted()
            self.axes[bone.name] = (inv @ Vector((1, 0, 0)), inv @ Vector((0, 0, 1)))
        # the pole angle depends on bone roll; pick the one that keeps the elbow below the shoulder line
        self._calibrate_poles()

    def _calibrate_poles(self) -> None:
        best = {}
        h = self.height
        for s, sign in (("l", -1), ("r", 1)):
            target, pole = self.targets[s]
            target.location = self.world(Vector((sign * 0.12 * h, 0.2 * h, 0.6 * h)))
            pole.location = self.world(Vector((sign * 0.3 * h, -0.2 * h, 0.3 * h)))
            c = self.rig.pose.bones[f"lowerarm_{s}"].constraints[0]
            scores = []
            for angle in (-180, -90, 0, 90):
                c.pole_angle = math.radians(angle)
                bpy.context.view_layer.update()
                elbow = self.rig.matrix_world @ self.rig.pose.bones[f"lowerarm_{s}"].head
                outward = self.to_local(elbow).x * sign
                scores.append((-elbow.z + 0.5 * outward, angle))
            best[s] = max(scores)[1]
            c.pole_angle = math.radians(best[s])
        self.pole_angles = best

    def _key_rot(self, name: str, frame: int, pitch: float = 0.0, yaw: float = 0.0, axis_override=None) -> None:
        pb = self.rig.pose.bones[name]
        x, z = self.axes[name]
        q = Quaternion(axis_override or x, pitch) @ Quaternion(z, yaw)
        pb.rotation_quaternion = q
        pb.keyframe_insert("rotation_quaternion", frame=frame)

    def key_pose(self, frame: int, pose) -> None:
        from blender_pendulum_motion import gaze_angles
        h = self.height
        for s, point, sign in (("l", pose.left, -1), ("r", pose.right, 1)):
            target, pole = self.targets[s]
            target.location = point
            target.keyframe_insert("location", frame=frame)
            pole.location = self.world(Vector((sign * 0.3 * h, -0.2 * h, 0.3 * h)))
            pole.keyframe_insert("location", frame=frame)
        lean = min(pose.lean, 1.1)
        pitch, yaw = gaze_angles(self, pose.gaze, lean)
        twist = max(-0.35, min(0.35, 0.35 * yaw))
        for name, share in (("pelvis", 0.1), ("spine_01", 0.3), ("spine_02", 0.3), ("spine_03", 0.3)):
            self._key_rot(name, frame, lean * share, twist / 4)
        for name, share in (("neck_01", 0.45), ("head", 0.55)):
            self._key_rot(name, frame, pitch * share, (yaw - twist) * share)
        for s, grip in (("l", pose.grip[0]), ("r", pose.grip[1])):
            for finger in FINGERS:
                for joint, share in (("01", 0.9), ("02", 1.2), ("03", 0.9)):
                    self._key_rot(f"{finger}_{joint}_{s}", frame, grip * share * CURL_SIGN, axis_override=CURL_AXIS)
            for joint in ("02", "03"):
                self._key_rot(f"thumb_{joint}_{s}", frame, grip * 0.5 * CURL_SIGN, axis_override=CURL_AXIS)

    def hand_segments(self) -> list:
        """World (wrist, fingertip) per hand for the hand boxes."""
        out = []
        for s in ("l", "r"):
            hand = self.rig.pose.bones[f"hand_{s}"]
            tip = self.rig.pose.bones[f"middle_03_{s}"]
            out.append((self.rig.matrix_world @ hand.head, self.rig.matrix_world @ tip.tail))
        return out

