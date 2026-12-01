"""Choreography for blender_pendulum_scene.py: what the operator's hands, trunk and eyes do in each step.

Each frame gets a raw pose (hand targets, forward bend, gaze target, grip, where each prop is); the hand targets,
bend and gaze are then smoothed forwards and backwards (zero phase), so moves between steps start a little before
the boundary and arrive smoothly instead of jumping. Props held in a hand are placed after smoothing, relative to
the smoothed hand, so they travel with it: the operator picks the caliper / ruler / phone up from the table, uses it
and puts it back.

The person object provides: height, place, facing, world(local) (person-local x = the person's right, y = forward,
z = up), offset(x, y, z) (person-local direction in world axes) and key_pose(frame, pose).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from mathutils import Euler, Vector

FPS = 5
G = 9.81
SMOOTH_SECONDS = 0.3


@dataclass
class Pose:
    left: Vector
    right: Vector
    lean: float
    gaze: Vector
    grip: tuple = (0.25, 0.25)
    props: dict = field(default_factory=dict)  # name -> ("world", loc, rot) or ("hand", side, offset, rot)


def lean_to(person, z: float) -> float:
    """Forward bend (radians) that brings the hands down to height z."""
    return max(0.0, min(1.1, (0.5 * person.height - z) / (0.4 * person.height) + 0.2))


def reach_lean(person, point: Vector, side: float) -> float:
    """Smallest forward bend (radians) that brings the shoulder on `side` (-1 left, +1 right) within arm's reach of
    `point` (wrist target)."""
    h = person.height
    local = person.to_local(point)
    if local.y < 0.15 * h:  # hands by the body: bending does not help
        return 0.0
    reach = 0.33 * h
    for step in range(23):
        lean = step * 0.05
        shoulder = Vector((side * 0.12 * h, 0.29 * h * math.sin(lean), 0.53 * h + 0.29 * h * math.cos(lean)))
        if (local - shoulder).length <= reach:
            return lean
    return 1.1


def gaze_angles(person, target: Vector, lean: float) -> tuple[float, float]:
    """Head pitch (down positive, on top of the trunk bend) and yaw (towards the person's left positive) that point
    the face at `target`."""
    h = person.height
    head = person.world(Vector((0.0, 0.37 * h * math.sin(lean), 0.53 * h + 0.37 * h * math.cos(lean))))
    d = person.to_local(target) - person.to_local(head)
    yaw = math.atan2(-d.x, max(0.05, d.y))
    pitch = math.atan2(-d.z, max(0.05, math.hypot(d.x, d.y))) - lean
    return max(-0.35, min(1.0, pitch)), max(-1.0, min(1.0, yaw))


def smoothstep(a: float, b: float, x: float) -> float:
    if b <= a:
        return 1.0 if x >= b else 0.0
    u = max(0.0, min(1.0, (x - a) / (b - a)))
    return u * u * (3 - 2 * u)


def mix(p, q, k: float):
    return p * (1 - k) + q * k


class Pendulum:
    """Angle over time: pulled out and released in the release step, swinging with slow decay, optionally
    stopped by hand at a given time."""

    def __init__(self, length: float, amplitude: float, release_time: float) -> None:
        self.omega = math.sqrt(G / length)
        self.amplitude = amplitude
        self.release_time = release_time
        self.stop_time: float | None = None

    def angle(self, t: float, pull: float | None = None) -> float:
        if pull is not None:
            return pull
        if t < self.release_time:
            return 0.0
        since = t - self.release_time
        value = self.amplitude * math.exp(-0.012 * since) * math.cos(self.omega * since)
        if self.stop_time is not None and t > self.stop_time:
            value *= math.exp(-4.0 * (t - self.stop_time))
        return value


def smooth(values: list, alpha: float) -> list:
    out = list(values)
    for i in range(1, len(out)):
        out[i] = out[i - 1] * (1 - alpha) + out[i] * alpha
    for i in range(len(out) - 2, -1, -1):
        out[i] = out[i + 1] * (1 - alpha) + out[i] * alpha
    return out


class Choreographer:
    def __init__(self, rng: random.Random, lab, person, plan: list, total: float) -> None:
        self.rng, self.lab, self.person, self.plan = rng, lab, person, plan
        self.frames = int(total * FPS)
        h = person.height
        self.h = h
        self.on_table = lab.table_h + 0.012
        self.steps = {step: (start, end) for step, start, end in plan}
        rel_start, rel_end = self.steps["释放摆球"]
        self.release_at = 0.55
        self.pendulum = Pendulum(lab.length, rng.uniform(0.12, 0.3), rel_start + self.release_at * (rel_end - rel_start))
        self.stops_pendulum = rng.random() < 0.6  # reach out and stop the bob before writing the result down
        if self.stops_pendulum:
            rec_start, rec_end = self.steps["读取结果并收尾"]
            self.pendulum.stop_time = rec_start + 0.12 * (rec_end - rec_start)
        self.record_style = rng.choices(("waist", "table", "chest", "paper"), weights=(5, 3, 1, 1))[0]
        self.timing_hold = rng.choice(("down", "down", "waist", "chest"))
        self.lean_scale = rng.uniform(0.3, 0.8)
        self.diam_reach = rng.uniform(0.12, 0.22)  # how far in front of the body the bob is held to measure it
        self.bow = rng.uniform(0.0, 0.25)  # extra head bow when reading the phone
        self.hang = (person.world(Vector((-0.14 * h, 0.04 * h, 0.48 * h))), person.world(Vector((0.14 * h, 0.04 * h, 0.48 * h))))
        self.rest = (person.world(Vector((-0.17 * h, 0.08 * h, 0.5 * h))), person.world(Vector((0.17 * h, 0.08 * h, 0.5 * h))))
        self.idle = self.hang if rng.random() < 0.6 else self.rest
        self.phone_hold = person.world(Vector((-0.06 * h, 0.2 * h, rng.uniform(0.56, 0.66) * h)))
        side = rng.choice((-1, 1))
        near_y = lab.table_size[1] / 2 - rng.uniform(0.08, 0.2)

        def spot(dx: float) -> Vector:
            return Vector((person.place.x + dx, near_y + rng.uniform(-0.1, 0.05), self.on_table))

        self.rests = {"caliper": spot(side * rng.uniform(0.15, 0.4)) + Vector((0, 0, 0.003)),
                      "ruler": spot(side * rng.uniform(0.1, 0.45)) + Vector((0, -0.05, 0.002)),
                      "phone": spot(-side * rng.uniform(0.05, 0.35)) + Vector((0, 0, 0.004)),
                      "paper": spot(-side * rng.uniform(0.1, 0.3)), "pen": spot(-side * rng.uniform(0.1, 0.3))}
        self.flat = {name: Euler((0, 0, rng.uniform(0, math.pi))) for name in self.rests}
        self.flat["ruler"] = Euler((math.pi / 2, 0, self.flat["ruler"].z))
        self.flat["pen"] = Euler((math.pi / 2, 0, self.flat["pen"].z))
        self.glance_seed = rng.uniform(0, 100)
        self.wobble = [rng.uniform(0, 10) for _ in range(6)]

    # ------------------------------------------------------------ helpers
    def wig(self, t: float, scale: float = 1.0) -> Vector:
        w = self.wobble
        return Vector((0.008 * math.sin(1.3 * t + w[0]) + 0.003 * math.sin(7 * t + w[1]),
                       0.005 * math.sin(1.1 * t + w[2]) + 0.002 * math.sin(9 * t + w[3]),
                       0.006 * math.sin(0.9 * t + w[4]) + 0.003 * math.sin(6 * t + w[5]))) * scale

    def facing_rot(self, extra: float = 0.0) -> Euler:
        return Euler((0, 0, self.person.facing - math.pi + extra))

    def at_rest(self, pose: Pose, *names: str) -> None:
        for name in names:
            pose.props[name] = ("world", self.rests[name], self.flat[name])

    def bob(self, t: float) -> Vector:
        return self.lab.bob_at(self.pendulum.angle(t))

    def glancing(self, t: float, period: float = 3.5, share: float = 0.3) -> bool:
        """True for a fraction `share` of the time, in irregular stretches (looking at the phone while timing)."""
        x = math.sin(t / period * 2 * math.pi + self.glance_seed) + 0.6 * math.sin(t / period * 4.7 + 2 * self.glance_seed)
        return x > 1.6 * (1 - 2 * share)

    # ------------------------------------------------------------ steps
    def carry(self, pose: Pose, name: str, side: str, phase: float, pick: float, place: float, work_hand: Vector,
              work_prop: tuple, rest_hand_other: Vector | None = None) -> Vector:
        """Pick a prop up from its rest spot during [0, pick), use it, and put it back during (place, 1]; returns the
        hand target. While held the prop follows `work_prop` = ("hand", offset, rot) or ("world", loc, rot)."""
        rest = self.rests[name] + Vector((0, 0, 0.03))
        if phase < pick:  # reach, grasp
            k = smoothstep(0, pick * 0.7, phase)
            hand = mix(self.idle[0 if side == "L" else 1], rest, k)
            if phase < pick * 0.7:
                self.at_rest(pose, name)
            else:
                pose.props[name] = ("hand", side, Vector((0, 0, -0.02)), self.flat[name])
            hand = mix(hand, work_hand, smoothstep(pick * 0.7, pick, phase))
            return hand
        if phase > place:  # bring it back and let go
            k = smoothstep(place, place + (1 - place) * 0.6, phase)
            hand = mix(work_hand, rest, k)
            if k < 1:
                pose.props[name] = ("hand", side, Vector((0, 0, -0.02)), self.flat[name])
            else:
                self.at_rest(pose, name)
            return hand
        if work_prop[0] == "hand":
            pose.props[name] = ("hand", side, work_prop[1], work_prop[2])
        else:
            pose.props[name] = work_prop
        return work_hand

    def held_bob(self) -> Vector:
        """Where the bob ends up when the operator draws it towards the body to measure it, as in the recordings:
        in front of the belly / chest, string taut (on the sphere of radius length around the pivot)."""
        lab, h = self.lab, self.h
        want = self.person.world(Vector((0.0, self.diam_reach * h, 0.0)))
        horiz = Vector((want.x - lab.pivot.x, want.y - lab.pivot.y, 0))
        d = lab.length + lab.bob_r
        if horiz.length > 0.8 * d:
            horiz = horiz.normalized() * 0.8 * d
        return lab.pivot + horiz + Vector((0, 0, -math.sqrt(d * d - horiz.length_squared)))

    def diameter(self, pose: Pose, t: float, phase: float) -> None:
        o = self.person.offset
        draw = smoothstep(0.22, 0.38, phase) * (1 - smoothstep(0.8, 0.92, phase))
        bob = mix(self.lab.bob_at(0.0), self.held_bob(), draw)
        pose.props["_bob"] = bob
        jaw = 0.002 + 0.015 * (1 - smoothstep(0.4, 0.75, phase))
        work_r = bob + o(0.06, 0.0, -0.01) + self.wig(t, 0.2)
        pose.right = self.carry(pose, "caliper", "R", phase, 0.2, 0.86, work_r,
                                ("world", bob + o(0.03 + jaw, 0.0, 0.0), self.facing_rot()))
        work_l = bob + o(-0.04, 0.01, 0.015) + self.wig(t, 0.2)  # fingers hold the bob
        pose.left = mix(pose.left, work_l, smoothstep(0.12, 0.25, phase) * (1 - smoothstep(0.86, 0.96, phase)))
        pose.lean = 0.05 + 0.3 * self.lean_scale * draw
        pose.gaze = bob
        pose.grip = (0.85, 0.8)

    def length(self, pose: Pose, t: float, phase: float) -> None:
        lab, o = self.lab, self.person.offset
        bob = lab.bob_at(0.0)
        mid = (lab.pivot + bob) / 2
        work_l = lab.pivot + o(0.0, 0.03, 0.0) + self.wig(t, 0.4)
        pose.left = self.carry(pose, "ruler", "L", phase, 0.18, 0.88, work_l,
                               ("world", mid + o(0.02, 0.0, 0.0), self.facing_rot()))
        work_r = bob + o(0.0, 0.03, 0.0) + self.wig(t, 0.8)
        pose.right = mix(pose.right, work_r, smoothstep(0.15, 0.3, phase) * (1 - smoothstep(0.85, 0.95, phase)))
        pose.lean = lean_to(self.person, mid.z) * 0.6 * self.lean_scale
        pose.gaze = lab.pivot if math.sin(1.1 * t + self.glance_seed) > 0.2 else bob  # read both ends of the ruler
        pose.grip = (0.85, 0.6)

    def phone_in(self, pose: Pose, side: str, where: Vector, tilt: float = 1.0) -> None:
        pose.props["phone"] = ("world", where, Euler((tilt, 0, self.person.facing - math.pi)))
        del side

    def release(self, pose: Pose, t: float, phase: float) -> None:
        o = self.person.offset
        amp = self.pendulum.amplitude
        hold = self.phone_hold + self.wig(t)
        pose.left = self.carry(pose, "phone", "L", phase, 0.2, 2.0, hold, ("hand", Vector((0.035, 0, 0.02)), Euler((1.1, 0, 0))))
        if phase < self.release_at:
            pull = amp * smoothstep(0.15, 0.4, phase)
            pose.props["_angle"] = pull
            pose.right = self.lab.bob_at(pull) + o(0.02, 0.0, 0.01)
            pose.gaze = self.lab.bob_at(pull)
            pose.grip = (0.8, 0.9)
        else:
            k = smoothstep(self.release_at, self.release_at + 0.25, phase)  # let go, then start the stopwatch
            pose.right = mix(self.lab.bob_at(amp) + o(0.02, 0.0, 0.03), hold + o(0.07, 0.0, 0.0), k)
            pose.gaze = mix(self.bob(t), hold, k)
            pose.grip = (0.8, 0.5)
        pose.lean = lean_to(self.person, self.lab.bob_at(0).z) * 0.4 * self.lean_scale

    def timing(self, pose: Pose, t: float) -> None:
        o = self.person.offset
        h = self.h
        if self.timing_hold == "down":
            pose.left, pose.right = self.hang[0] + self.wig(t, 0.4), self.hang[1] + self.wig(t, 0.4)
            pose.props["phone"] = ("hand", "R", Vector((0, 0, -0.06)), Euler((math.pi / 2, 0, math.pi / 2)))
        elif self.timing_hold == "waist":
            pose.right = self.person.world(Vector((0.06 * h, 0.16 * h, 0.56 * h))) + self.wig(t, 0.5)
            pose.left = self.hang[0] + self.wig(t, 0.4)
            pose.props["phone"] = ("hand", "R", Vector((0, 0, 0.02)), Euler((0.7, 0, 0)))
        else:
            pose.left = self.phone_hold + self.wig(t, 0.5)
            pose.right = pose.left + o(0.07, 0.0, 0.0)
            pose.props["phone"] = ("hand", "L", o(0.035, 0, 0.02), Euler((1.0, 0, 0)))
        phone = pose.right if self.timing_hold != "chest" else pose.left
        pose.gaze = phone if self.glancing(t) else self.bob(t)
        pose.lean = 0.03
        pose.grip = (0.7, 0.7) if self.timing_hold == "chest" else (0.3, 0.75)

    def record(self, pose: Pose, t: float, phase: float) -> None:
        o, h = self.person.offset, self.h
        tap = Vector((0, 0, 0.012 * max(0.0, math.sin(9 * t))))
        stopping = self.stops_pendulum and phase < 0.2
        if self.record_style in ("waist", "chest"):
            z = 0.56 if self.record_style == "waist" else 0.66
            hold = self.person.world(Vector((-0.04 * h, 0.17 * h, z * h))) + self.wig(t, 0.3)
            pose.left = hold
            pose.right = hold + o(0.07, 0.0, 0.0) + tap
            pose.props["phone"] = ("hand", "L", o(0.035, 0, 0.02), Euler((0.6, 0, 0)))
            pose.gaze = hold
            pose.lean = 0.08 + 0.15 * (self.record_style == "waist")
            pose.grip = (0.7, 0.35)
        elif self.record_style == "table":
            spot = self.rests["phone"]
            k = smoothstep(0.0, 0.15, phase)
            pose.left = mix(self.phone_hold, spot + o(-0.06, 0.0, 0.03), k) + self.wig(t, 0.2)
            pose.right = spot + o(0.0, 0.02, 0.04) + tap
            if k < 1:
                pose.props["phone"] = ("hand", "L", o(0.035, 0, 0.0), Euler((0.3, 0, 0)))
            else:
                self.at_rest(pose, "phone")
            pose.gaze = spot
            pose.lean = lean_to(self.person, self.on_table) * 0.9
            pose.grip = (0.4, 0.35)
        else:
            paper = self.rests["paper"]
            pen = paper + Vector((0.04 * math.sin(3 * t), 0.03 * math.sin(1.3 * t), 0.02))
            pose.right = pen + Vector((0, 0, 0.06))
            pose.left = paper + o(-0.12, 0.0, 0.02)
            pose.props["pen"] = ("world", pen, Euler((0.5, 0, 0.3)))
            self.at_rest(pose, "phone")
            pose.gaze = paper
            pose.lean = lean_to(self.person, self.on_table) * 0.9
            pose.grip = (0.3, 0.8)
        if stopping:  # free hand reaches out and stops the swinging bob first
            k = smoothstep(0.0, 0.08, phase) * (1 - smoothstep(0.14, 0.2, phase))
            pose.right = mix(pose.right, self.bob(t) + o(0.02, 0.0, 0.0), k)
            pose.gaze = mix(pose.gaze, self.bob(t), k)
            pose.lean = max(pose.lean, lean_to(self.person, self.lab.bob_at(0).z) * 0.4 * k)
        pose.gaze = pose.gaze + Vector((0, 0, -0.05 * self.bow))

    # ------------------------------------------------------------ main
    def raw_pose(self, frame: int) -> Pose:
        t = frame / FPS
        idle_l, idle_r = self.idle
        pose = Pose(idle_l + self.wig(t), idle_r - self.wig(t), 0.05, self.lab.bob_at(0.0) + Vector((0, 0, -0.1)))
        self.at_rest(pose, *self.rests)
        rel_start = self.steps["释放摆球"][0]
        if t >= rel_start:  # the phone stays in hand from the release onwards unless a step puts it down
            pose.props["phone"] = ("hand", "L", Vector((0.03, 0, 0.0)), Euler((1.2, 0, 0)))
            pose.left = self.phone_hold + self.wig(t, 0.5) if self.timing_hold != "down" else pose.left
        active = next(((s, a, b) for s, a, b in self.plan if a <= t < b), None)
        if active:
            step, a, b = active
            phase = (t - a) / (b - a)
            if step == "测量摆球直径":
                self.diameter(pose, t, phase)
            elif step == "测量摆长":
                self.length(pose, t, phase)
            elif step == "释放摆球":
                self.release(pose, t, phase)
            elif step == "测量周期":
                self.timing(pose, t)
            else:
                self.record(pose, t, phase)
        elif t > self.steps["读取结果并收尾"][1] and self.record_style in ("waist", "chest"):
            pose.props["phone"] = ("hand", "L", Vector((0.03, 0, 0.0)), Euler((1.2, 0, 0)))
        # bend just enough that both hands actually reach their targets
        pose.lean = max(pose.lean, reach_lean(self.person, pose.left, -1), reach_lean(self.person, pose.right, 1))
        return pose

    def run(self, key) -> int:
        poses = [self.raw_pose(f) for f in range(self.frames)]
        alpha = 1 - math.exp(-1 / (FPS * SMOOTH_SECONDS))
        lefts = smooth([p.left for p in poses], alpha)
        rights = smooth([p.right for p in poses], alpha)
        leans = smooth([p.lean for p in poses], alpha)
        gazes = smooth([p.gaze for p in poses], alpha * 0.8)
        grips = smooth([Vector(p.grip + (0,)) for p in poses], alpha)
        props = self.lab.props
        for f, pose in enumerate(poses):
            pose.left, pose.right, pose.lean, pose.gaze = lefts[f], rights[f], leans[f], gazes[f]
            pose.grip = (grips[f].x, grips[f].y)
            self.person.key_pose(f, pose)
            t = f / FPS
            if "_bob" in pose.props:  # bob drawn towards the operator: point the string at it
                self.lab.swing_point(f, pose.props.pop("_bob"))
            else:
                self.lab.swing_key(f, pose.props.pop("_angle", self.pendulum.angle(t)))
            for name, spec in pose.props.items():
                if spec[0] == "world":
                    loc, rot = spec[1], spec[2]
                else:  # held: follow the smoothed hand target, rotation relative to the person
                    hand = pose.left if spec[1] == "L" else pose.right
                    loc = hand + spec[2]
                    rot = Euler((spec[3].x, spec[3].y, spec[3].z + self.person.facing - math.pi))
                key(props[name], f, location=loc, rotation=rot)
        return self.frames
