"""Sim-to-real calibration scaffold (Phase 7 prep — no physical hand required).

Builds a per-finger Hall-angle <-> commanded-closure <-> servo-PWM table by sweeping
each finger in the MuJoCo digital twin. On the real hand this table is *refined* with
``scripts/calibrate_servos.py`` (drive each tendon, record the SS49E reading), but the
sim version gives a principled starting point and lets ``hall_to_closure`` decode the
firmware's Hall readback today, fully dry. The physical grasp trials themselves remain
hardware-gated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..common.handspec import FINGERS
from ..sim.hand_env import HandEnv
from .commands import channel_map, closure_to_commands

_JOINTS = ("mcp", "pip", "dip")


def _finger_hall(env: HandEnv, name: str) -> float:
    total = 0.0
    for j in _JOINTS:
        try:
            total += abs(env.hall(f"{name}_{j}_hall"))
        except (KeyError, ValueError):
            pass
    return total


def build_calibration(steps: int = 11, settle: int = 200) -> dict:
    """Sweep each finger 0..1 in the bare-hand sim (gravity off) and record the
    Hall angle and the servo PWM at each commanded closure."""
    env = HandEnv()
    env.model.opt.gravity[:] = 0.0
    chmap = channel_map()
    table: dict[str, dict] = {}
    closures = [k / (steps - 1) for k in range(steps)]
    for f in FINGERS:
        halls, pwms = [], []
        for t in closures:
            env.reset()
            env.model.opt.gravity[:] = 0.0
            env.set_all_fingers(0.0)
            env.set_finger(f.name, t)
            env.step(settle)
            halls.append(round(_finger_hall(env, f.name), 6))
            pwms.append(closure_to_commands(t)[chmap[f.name]][1])
        table[f.name] = {"closure": closures, "hall": halls, "pwm": pwms}
    return table


def save_calibration(table: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    return path


def load_calibration(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hall_to_closure(table: dict, finger: str, hall_value: float) -> float:
    """Decode a Hall reading back to a closure fraction via the calibration curve."""
    row = table[finger]
    halls = np.asarray(row["hall"], dtype="float64")
    closures = np.asarray(row["closure"], dtype="float64")
    order = np.argsort(halls)                       # interp needs increasing x
    return float(np.interp(hall_value, halls[order], closures[order]))
