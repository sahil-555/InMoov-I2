#!/usr/bin/env python3
"""Arm assembly stage renders + GIFs from assets/arm/scene_arm.xml.

Stages (arm_step_N_{iso,front,side}.png in assembly_visuals/):
 1 forearm shells + elbow ring
 2 servo bed + 6 motors + pulleys/tensioner (shells ghosted = INTERNAL view)
 3 wrist rotation stack + gears (ghost forearm)
 4 elbow shaft gear + piston drive (ghost bicep)
 5 bicep shells + rotation gearbox internals (ghost shells = INTERNAL gears)
 6 complete arm with hand

GIFs: arm_turntable.gif, arm_elbow_flex.gif, arm_forearm_rotation.gif
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets" / "arm" / "scene_arm.xml"
OUT = ROOT / "assembly_visuals"
OUT.mkdir(exist_ok=True)

W, H = 960, 720
HILITE = np.array([0.95, 0.45, 0.10, 1.0])
GHOST_A = 0.13

model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
BASE = model.geom_rgba.copy()
model.site_rgba[:, 3] = 0.0
model.vis.headlight.ambient[:] = (0.32, 0.32, 0.32)
model.vis.headlight.diffuse[:] = (0.65, 0.65, 0.65)

renderer = mujoco.Renderer(model, height=H, width=W)

MESH_ID = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i): i
           for i in range(model.nmesh)}


def geoms_by_mesh(names: list[str]) -> list[int]:
    ids = {MESH_ID[n] for n in names if n in MESH_ID}
    out = []
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] in ids:
            out.append(g)
    return out


def hand_geoms() -> list[int]:
    """All geoms belonging to hand bodies (prefixed h_ or under hand_mount)."""
    out = []
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if name.startswith("h_") or name == "hand_mount":
            out.append(g)
    return out


FOREARM_SHELLS = ["robring", "robpart2", "robpart3", "robpart4", "robpart5"]
SERVO_BAY = ["servobed", "servo", "pulleys", "tensioner", "cablefront", "cableback"]
WRIST_ROT = ["rotawrist1", "rotawrist2", "rotawrist3", "wristgears", "cableholderwrist"]
ELBOW = ["elbowshaftgear", "pistonbase", "piston"]
BICEP_SHELLS = ["higharmside", "lowarmside", "reinforcer",
                "armtopcover1", "armtopcover2", "armtopcover3"]
GEARBOX = ["rotcenter", "rotgear", "rotworm", "rotmit", "rottit",
           "gearholder", "spacer", "servobase", "servoholder"]
ALL_ARM = FOREARM_SHELLS + SERVO_BAY + WRIST_ROT + ELBOW + BICEP_SHELLS + GEARBOX


def reset():
    model.geom_rgba[:] = BASE
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


def apply(visible=None, ghost=None, hilite=None, hide_hand=False):
    """visible: mesh names fully shown; ghost: shells at low alpha; hilite: orange."""
    vis = set(visible or [])
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[g])
            if nm and nm.startswith("hand_"):
                continue  # hand handled separately
            if nm not in vis:
                model.geom_rgba[g, 3] = 0.0
    for names, alpha in ((ghost or [], GHOST_A),):
        for g in geoms_by_mesh(names):
            model.geom_rgba[g] = BASE[g]
            model.geom_rgba[g, 3] = alpha
    for g in geoms_by_mesh(hilite or []):
        model.geom_rgba[g] = HILITE
    if hide_hand:
        for g in hand_geoms():
            model.geom_rgba[g, 3] = 0.0


def frame(elev, azim, pad=2.05):
    gs = [g for g in range(model.ngeom) if model.geom_rgba[g, 3] > 0.02]
    pts = np.array([data.geom_xpos[g] for g in gs])
    rb = np.array([model.geom_rbound[g] for g in gs])
    c = 0.5 * (pts.min(0) + pts.max(0))
    r = float((np.linalg.norm(pts - c, axis=1) + rb).max())
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = c
    cam.distance = max(r * pad, 0.15)
    cam.elevation = elev
    cam.azimuth = azim
    return cam


def shoot(path, elev, azim):
    renderer.update_scene(data, camera=frame(elev, azim))
    px = renderer.render()
    Image.fromarray(px).save(path)
    return float(px.std())


VIEWS = {"iso": (-25, 140), "front": (-8, 90), "side": (-15, 180)}

STAGES = [
    (1, dict(visible=FOREARM_SHELLS, hilite=FOREARM_SHELLS, hide_hand=True)),
    (2, dict(visible=FOREARM_SHELLS + SERVO_BAY, ghost=FOREARM_SHELLS,
             hilite=SERVO_BAY, hide_hand=True)),
    (3, dict(visible=FOREARM_SHELLS + WRIST_ROT, ghost=FOREARM_SHELLS,
             hilite=WRIST_ROT, hide_hand=True)),
    (4, dict(visible=FOREARM_SHELLS + BICEP_SHELLS + ELBOW, ghost=BICEP_SHELLS + FOREARM_SHELLS,
             hilite=ELBOW, hide_hand=True)),
    (5, dict(visible=BICEP_SHELLS + GEARBOX, ghost=BICEP_SHELLS,
             hilite=GEARBOX, hide_hand=True)),
    (6, dict(visible=ALL_ARM)),
]

for step, cfg in STAGES:
    reset()
    apply(**cfg)
    mujoco.mj_forward(model, data)
    for label, (e, a) in VIEWS.items():
        std = shoot(OUT / f"arm_step_{step}_{label}.png", e, a)
        print(f"arm step {step} {label:5s} std={std:5.1f}{'' if std > 5 else '  LOW'}")

# ---------------- GIFs ----------------
GW, GH = 480, 360
gr = mujoco.Renderer(model, height=GH, width=GW)


def gif(frames, path, ms=70):
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)
    print(f"gif: {path.name} ({len(frames)} frames, {path.stat().st_size/1024:.0f} KB)")


def jset(name, val):
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    data.qpos[model.jnt_qposadr[j]] = val


reset()
apply(visible=ALL_ARM)
mujoco.mj_forward(model, data)
cam0 = frame(-22, 0)
c0, d0 = cam0.lookat.copy(), cam0.distance

def cam(elev, azim):
    k = mujoco.MjvCamera()
    k.type = mujoco.mjtCamera.mjCAMERA_FREE
    k.lookat[:] = c0
    k.distance = d0
    k.elevation = elev
    k.azimuth = azim
    return k

# turntable
fr = []
for az in range(0, 360, 10):
    gr.update_scene(data, camera=cam(-22, az))
    fr.append(gr.render())
gif(fr, OUT / "arm_turntable.gif")

# elbow flex 0 -> 95deg -> 0
fr = []
for t in np.concatenate([np.linspace(0, 1.65, 22), np.linspace(1.65, 0, 22)]):
    jset("elbow", t)
    mujoco.mj_forward(model, data)
    gr.update_scene(data, camera=cam(-15, 175))
    fr.append(gr.render())
gif(fr, OUT / "arm_elbow_flex.gif")

# forearm rotation -80 -> +80 -> back
jset("elbow", 0.5)
fr = []
for t in np.concatenate([np.linspace(0, 1.4, 15), np.linspace(1.4, -1.4, 30), np.linspace(-1.4, 0, 15)]):
    jset("forearm_rot", t)
    mujoco.mj_forward(model, data)
    gr.update_scene(data, camera=cam(-20, 120))
    fr.append(gr.render())
gif(fr, OUT / "arm_forearm_rotation.gif")

print("\nARM RENDERS DONE")
