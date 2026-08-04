#!/usr/bin/env python3
"""Assembly-stage renders + motion GIFs from the VALIDATED MuJoCo twin.

Uses assets/hand/inmoov_i2.xml (real printed meshes, real scale, tested physics).
Each guide step -> 3 views (iso / front / side), auto-framed on visible parts,
newly-added parts highlighted orange. Step 8 poses come from real physics
(tendon actuators stepped), not hand-set angles.

Outputs (assembly_visuals/):
  assembly_step_01..08_{iso,front,side}.png   staged stills, 960x720
  hand_turntable.gif                          360 deg spin, rest pose
  hand_close.gif                              tendon-driven full close (physics)
  hand_pinch.gif                              thumb-index pinch (physics)
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets" / "hand" / "inmoov_i2.xml"
OUT = ROOT / "assembly_visuals"
OUT.mkdir(exist_ok=True)

W, H = 960, 720
HIGHLIGHT = (0.95, 0.45, 0.10, 1.0)   # orange: parts added this step
SILICONE = (0.16, 0.16, 0.18, 1.0)    # dark: Zorroseal pads

FINGERS4 = ["pinky", "ring", "middle", "index"]
FINGER_BODIES = {f: [f + "_prox", f + "_mid", f + "_dist"] for f in FINGERS4}
THUMB_BODIES = ["thumb_base", "thumb_prox", "thumb_mid"]
ALL_DIGITS = sum(FINGER_BODIES.values(), []) + THUMB_BODIES

model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)
BASE_RGBA = model.geom_rgba.copy()

# clean product shots: no site markers, brighter fill light
model.site_rgba[:, 3] = 0.0
model.vis.headlight.ambient[:] = (0.30, 0.30, 0.30)
model.vis.headlight.diffuse[:] = (0.7, 0.7, 0.7)

renderer = mujoco.Renderer(model, height=H, width=W)


def bid(name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def geoms_of(body_names: list[str]) -> list[int]:
    ids = {bid(n) for n in body_names}
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] in ids]


def set_alpha(body_names: list[str], alpha: float) -> None:
    for g in geoms_of(body_names):
        if BASE_RGBA[g, 3] > 0:            # never resurrect hidden colliders
            model.geom_rgba[g, 3] = alpha


def set_color(body_names: list[str], rgba) -> None:
    for g in geoms_of(body_names):
        if BASE_RGBA[g, 3] > 0:
            model.geom_rgba[g] = rgba


def hide_floor() -> None:
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if g >= 0:
        model.geom_rgba[g, 3] = 0.0


def reset_visuals() -> None:
    model.geom_rgba[:] = BASE_RGBA
    hide_floor()
    set_alpha(["forearm"], 0.0)   # placeholder box, not a printed part


def set_pose(joints: dict[str, float]) -> None:
    mujoco.mj_resetData(model, data)
    for name, val in joints.items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j >= 0:
            data.qpos[model.jnt_qposadr[j]] = val
    mujoco.mj_forward(model, data)


def physics_pose(ctrl: dict[str, float], steps: int = 400) -> None:
    """Drive actuators and let real physics settle (honest posing)."""
    mujoco.mj_resetData(model, data)
    for name, val in ctrl.items():
        a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if a >= 0:
            data.ctrl[a] = val
    for _ in range(steps):
        mujoco.mj_step(model, data)


def frame_camera(visible: list[str]) -> tuple[np.ndarray, float]:
    """Auto-frame: center + distance from visible geom positions."""
    gs = [g for g in geoms_of(visible) if model.geom_rgba[g, 3] > 0]
    pts = np.array([data.geom_xpos[g] for g in gs])
    rbound = np.array([model.geom_rbound[g] for g in gs])
    center = 0.5 * (pts.min(0) + pts.max(0))
    radius = float((np.linalg.norm(pts - center, axis=1) + rbound).max())
    return center, max(radius * 2.05, 0.13)


def shoot(visible: list[str], elev: float, azim: float, path: Path) -> float:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    center, dist = frame_camera(visible)
    cam.lookat[:] = center
    cam.distance = dist
    cam.elevation = elev
    cam.azimuth = azim
    renderer.update_scene(data, camera=cam)
    px = renderer.render()
    Image.fromarray(px).save(path)
    return float(px.std())


VIEWS = {"iso": (-28, 140), "front": (35, 90), "side": (-12, 180)}

CURL = {}
for f in FINGERS4:
    CURL[f + "_mcp"], CURL[f + "_pip"], CURL[f + "_dip"] = 0.9, 1.1, 0.6
HALF = {k: v * 0.5 for k, v in CURL.items()}

# (step, visible bodies, highlighted bodies, pose dict or ("physics", ctrl), extra recolor)
STAGES = [
    (1, ["palm"], ["palm"], {}, None),
    (2, ["palm"] + FINGER_BODIES["index"], FINGER_BODIES["index"], {}, None),
    (3, ["palm"] + ALL_DIGITS, ALL_DIGITS, {}, None),
    (4, ["palm"] + ALL_DIGITS, [], {}, None),                      # palmar routing view
    (5, ["palm"] + ALL_DIGITS, [], HALF, None),                    # tendons pulling
    (6, ["palm"] + ALL_DIGITS, [],
        {}, [(["pinky_dist", "ring_dist", "middle_dist", "index_dist", "thumb_mid"], SILICONE)]),
    (7, ["palm"] + ALL_DIGITS, [], {"wrist": 0.5}, None),
    (8, ["palm"] + ALL_DIGITS, [],
        ("physics", {"pinky_act": 2.8, "ring_act": 2.8, "middle_act": 2.8, "index_act": 2.8,
                     "thumb_act": 1.9, "thumb_opp_act": 1.0}), None),
]

# Step 4 wants palmar emphasis: swap iso for an under view
VIEW_OVERRIDES = {4: {"iso": (55, 140), "front": (55, 90), "side": (35, 180)}}

print(f"model: {model.nbody} bodies, {model.nu} actuators, {model.ntendon} tendons")

report = []
for step, visible, highlight, pose, recolor in STAGES:
    reset_visuals()
    hidden = [b for b in ["forearm", "palm"] + ALL_DIGITS if b not in visible]
    set_alpha(hidden, 0.0)
    if highlight:
        set_color(highlight, HIGHLIGHT)
    if recolor:
        for bodies, rgba in recolor:
            set_color(bodies, rgba)

    if isinstance(pose, tuple) and pose[0] == "physics":
        physics_pose(pose[1])
    else:
        set_pose(pose)

    views = VIEW_OVERRIDES.get(step, VIEWS)
    for label, (elev, azim) in views.items():
        p = OUT / f"assembly_step_{step:02d}_{label}.png"
        std = shoot(visible, elev, azim, p)
        flag = "" if std > 6 else "  <-- LOW CONTRAST, CHECK"
        report.append(f"step {step} {label:5s} std={std:5.1f}{flag}")
print("\n".join(report))

# ---------------- GIFs ----------------

def save_gif(frames: list[np.ndarray], path: Path, ms: int = 70) -> None:
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
    print(f"gif: {path.name} ({len(frames)} frames, {path.stat().st_size/1024:.0f} KB)")


def cam_at(center, dist, elev, azim):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center
    cam.distance = dist
    cam.elevation = elev
    cam.azimuth = azim
    return cam


GIF_W, GIF_H = 480, 360
gif_renderer = mujoco.Renderer(model, height=GIF_H, width=GIF_W)

# 1) Turntable: rest pose, full hand, 360 deg
reset_visuals()
set_pose({})
center, dist = frame_camera(["palm"] + ALL_DIGITS)
frames = []
for azim in range(0, 360, 10):
    gif_renderer.update_scene(data, camera=cam_at(center, dist, -25, azim))
    frames.append(gif_renderer.render())
save_gif(frames, OUT / "hand_turntable.gif")

# 2) Tendon close: ramp all finger tendons (real physics)
def motion_gif(targets: dict[str, float], path: Path, total_steps=500, every=12):
    reset_visuals()
    mujoco.mj_resetData(model, data)
    ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n): v
           for n, v in targets.items()}
    frames = []
    for i in range(total_steps):
        ramp = min(1.0, i / (total_steps * 0.7))
        for a, v in ids.items():
            data.ctrl[a] = v * ramp
        mujoco.mj_step(model, data)
        if i % every == 0:
            gif_renderer.update_scene(data, camera=cam_at(center, dist, -25, 140))
            frames.append(gif_renderer.render())
    save_gif(frames, path)


motion_gif({"pinky_act": 3.6, "ring_act": 3.6, "middle_act": 3.6, "index_act": 3.6,
            "thumb_act": 2.4, "thumb_opp_act": 1.0}, OUT / "hand_close.gif")

# 3) Pinch: PINCH_DRIVE from hand_env (opp 1.1, flex 0.0, thumb .7, index .75 of range)
motion_gif({"thumb_opp_act": 1.1, "thumb_cmc_flex_act": 0.0,
            "thumb_act": 0.7 * 3.31613, "index_act": 0.75 * 4.53786},
           OUT / "hand_pinch.gif")

print("\nDONE. All outputs in assembly_visuals/")
