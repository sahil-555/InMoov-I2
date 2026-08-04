"""Physics-based grasp success (the proposal's Phase-2 dynamic grasp, BODex/DexGrasp
style) — the "next level" upgrade over the analytic label.

A grasp is real only if the fingers close on the object and **hold it against gravity
and a shake perturbation**: close (gravity off, settle) -> enable gravity -> apply an
oscillating lateral force -> success = the object is still in contact and barely moved.
This is the honest in-sim grasp criterion that replaces ``analytic_graspable`` for
training/eval. Pure MuJoCo; gravity-off close mirrors ``grasp_sampler.contact_probe``.
"""
from __future__ import annotations

import mujoco

from .hand_env import HandEnv
from .scene import make_scene

DISP_THRESH = 0.03    # m — object may drift this far during load and still count held
CONTACT_MIN = 1       # finger/object contacts required after the perturbation


def physics_grasp(shape: str = "box", size=(0.012, 0.012, 0.012),
                  pos=(0.0, 0.04, 0.0), close: float = 1.0, close_steps: int = 8,
                  settle: int = 80, step_close: int = 40, grav_steps: int = 250,
                  shake_steps: int = 120, shake_force: float = 0.2,
                  disp_thresh: float = DISP_THRESH, contact_min: int = CONTACT_MIN,
                  model=None) -> dict:
    """Run one dynamic grasp and report whether the object was held.

    Returns ``{success, contacts_closed, contacts_after, displacement, lifted_ok}``.
    """
    m = model if model is not None else make_scene(shape=shape, size=size, pos=pos)
    env = HandEnv.from_model(m)
    if not env.has_object():
        return {"success": False, "contacts_closed": 0, "contacts_after": 0,
                "displacement": 0.0, "lifted_ok": False}

    # --- close on the object (gravity off so the object doesn't fall pre-grasp) ---
    env.model.opt.gravity[:] = 0.0
    env.set_all_fingers(0.0)
    env.step(settle)
    for i in range(1, close_steps + 1):
        env.set_all_fingers(close * i / close_steps)
        env.step(step_close)
    contacts_closed = env.object_contacts()
    p0 = env.object_pos().copy()

    # --- load: gravity must be held by the grasp ---
    env.model.opt.gravity[:] = [0.0, 0.0, -9.81]
    env.step(grav_steps)
    held_gravity = env.object_contacts() >= contact_min

    # --- shake: oscillating lateral force to test stability ---
    bid = env.model.body("object").id
    for k in range(shake_steps):
        sign = 1.0 if (k // 20) % 2 == 0 else -1.0
        env.data.xfrc_applied[bid][:3] = [shake_force * sign, 0.0, 0.0]
        env.step(1)
    env.data.xfrc_applied[bid][:3] = 0.0

    p1 = env.object_pos()
    displacement = float(((p1 - p0) ** 2).sum() ** 0.5)
    contacts_after = env.object_contacts()
    success = bool(contacts_after >= contact_min and displacement < disp_thresh)
    return {"success": success, "contacts_closed": int(contacts_closed),
            "contacts_after": int(contacts_after), "displacement": round(displacement, 4),
            "lifted_ok": bool(held_gravity)}
