"""Pose -> servo (channel, PWM) mapping — shared by the controller and run_live.

Tendon-driven hand: one forearm MG995 flexes each finger via its tendon (the spring
returns it), so a per-finger total flex maps to one servo. Channel order matches
``docs/hardware.md`` (0 pinky, 1 ring, 2 middle, 3 index, 4 thumb, 5 wrist).
"""
from __future__ import annotations

import math

from ..common.handspec import FINGERS, WRIST_RANGE
from ..common.jointstate import JointState
from .servo_map import ServoCal, angle_to_pwm

SLACK_RAD = math.radians(3)


def channel_map() -> dict[str, int]:
    """Servo channels: 5 finger tendons + wrist, then the 2 thumb-base servos
    (opposition + CMC flexion — the spare forearm servos for the opposable thumb).
    Order: pinky0 ring1 middle2 index3 thumb4 wrist5 thumb_opp6 thumb_cmc_flex7."""
    ch: dict[str, int] = {}
    i = 0
    for f in FINGERS:          # one arm servo per finger tendon
        ch[f.name] = i
        i += 1
    ch["wrist"] = i
    i += 1
    ch["thumb_opp"] = i
    i += 1
    ch["thumb_cmc_flex"] = i
    return ch


def pose_to_commands(js: JointState, chmap: dict[str, int] | None = None
                     ) -> list[tuple[int, int]]:
    """Map a JointState to [(channel, pwm_us)]. Per finger: total tendon flex -> one
    servo; wrist mapped across its range."""
    chmap = chmap or channel_map()
    cmds: list[tuple[int, int]] = []
    for f in FINGERS:
        flex = sum(js.fingers[f.name])
        flex_max = sum(hi for _, hi in f.joint_limits)
        cal = ServoCal(0.0, flex_max, slack_rad=SLACK_RAD)
        cmds.append((chmap[f.name], angle_to_pwm(cal, flex)))
    wlo, whi = WRIST_RANGE
    cmds.append((chmap["wrist"], angle_to_pwm(ServoCal(wlo, whi), js.wrist)))
    return cmds


def closure_to_commands(closure: float, wrist: float = 0.0) -> list[tuple[int, int]]:
    """Servo commands for a uniform finger-curl fraction + wrist angle."""
    js = JointState.curled(closure)
    js.wrist = wrist
    return pose_to_commands(js)
