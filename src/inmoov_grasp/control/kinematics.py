"""Forward kinematics for the InMoov i2 hand (planar per-finger + wrist pitch).

Each finger is a 3-link planar chain in its own (yaw-rotated) plane; joints curl
about the finger's `curl_axis`. The wrist is a single pitch hinge about the palm
x-axis applied to every finger point. Implemented in pure Python (no numpy) so it
imports and tests without the heavy ML stack, and mirrors the JS FK in the viewer.
"""
from __future__ import annotations

import math

from ..common.handspec import Finger, get_finger


def _rot_x(p: tuple[float, float, float], a: float) -> tuple[float, float, float]:
    x, y, z = p
    ca, sa = math.cos(a), math.sin(a)
    return (x, y * ca - z * sa, y * sa + z * ca)


def finger_chain(finger: Finger, angles, wrist: float = 0.0):
    """Return joint positions [base, j1, j2, fingertip] in the palm frame (m).

    `angles` are per-joint curl angles (rad), length == finger.n_joints.
    """
    if len(angles) != finger.n_joints:
        raise ValueError(f"{finger.name}: expected {finger.n_joints} angles, got {len(angles)}")
    fx, fy, _ = finger.forward
    bx, by, bz = finger.base
    cum = 0.0
    along = 0.0
    down = 0.0
    pts = [(bx, by, bz)]
    for link, a in zip(finger.links, angles):
        cum += a
        along += link * math.cos(cum)
        down += link * math.sin(cum)
        pts.append((bx + fx * along, by + fy * along, bz - down))
    if wrist:
        pts = [_rot_x(p, wrist) for p in pts]
    return pts


def fingertip(finger: Finger, angles, wrist: float = 0.0) -> tuple[float, float, float]:
    return finger_chain(finger, angles, wrist)[-1]


def fingertip_by_name(name: str, angles, wrist: float = 0.0) -> tuple[float, float, float]:
    return fingertip(get_finger(name), angles, wrist)
