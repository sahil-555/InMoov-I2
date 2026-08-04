"""Grasp labelling for the InMoov i2 hand.

v1 label = the proposal's ANALYTIC shape-primitive criterion: a grasp is feasible when
the object fits the hand's opening and sits in the reachable workspace. Deterministic and
robust — the proposal explicitly uses the analytic path as the in-sim label generator and
guaranteed baseline. The full physics close/lift/shake grasp (BODex/DexGraspBench) is the
Phase-2 upgrade; `contact_probe()` exposes the MuJoCo finger-contact count to build on.
"""
from __future__ import annotations

import mujoco

from ..common import handspec as hs
from .scene import make_scene

GRASP_MIN_HALF = 0.004   # m half-extent: below this the fingers can't seat
GRASP_MAX_HALF = 0.018   # m half-extent: above this the hand can't close around it
WORKSPACE = {"x": (-0.03, 0.03), "y": (0.03, 0.08), "z": (-0.03, 0.03)}


def _in_workspace(pos) -> bool:
    return all(lo <= p <= hi for p, (lo, hi) in
               zip(pos, (WORKSPACE["x"], WORKSPACE["y"], WORKSPACE["z"])))


def analytic_graspable(size, pos) -> bool:
    h = max(size)
    return (GRASP_MIN_HALF <= h <= GRASP_MAX_HALF) and _in_workspace(pos)


def simulate_grasp(shape: str = "box", size=(0.012, 0.012, 0.012),
                   pos=(0.0, 0.05, 0.0)) -> dict:
    ok = analytic_graspable(size, pos)
    return {"success": ok, "max_half_mm": round(max(size) * 1000, 1),
            "in_workspace": _in_workspace(pos),
            "pos": tuple(round(float(p), 4) for p in pos)}


def contact_probe(shape: str = "box", size=(0.012, 0.012, 0.012),
                  pos=(0.0, 0.05, 0.0), close: float = 1.0) -> int:
    """MuJoCo finger-object contact count (gravity off). Informational; Phase 2 builds
    the dynamics-based grasp success on top of this."""
    m = make_scene(shape=shape, size=size, pos=pos)
    m.opt.gravity[:] = 0.0
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    bid = m.body("object").id
    objg = {g for g in range(m.ngeom) if m.geom_bodyid[g] == bid}
    for f in hs.FINGERS:
        d.ctrl[m.actuator(f"{f.name}_act").id] = close * sum(hi for _, hi in f.joint_limits)
    for _ in range(600):
        mujoco.mj_step(m, d)
    return int(sum(1 for c in d.contact[:d.ncon] if c.geom1 in objg or c.geom2 in objg))
