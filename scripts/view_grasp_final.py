"""Live MuJoCo viewer for the FINAL, fixed grasp scene.

The object rests on a support plate at a pre-grasp pose OUTSIDE the finger volume,
then the hand closes onto it under contact cutoff — so what you see is genuine
surface contact, not an object spawned inside the hand.

Orbit / pan / zoom with the mouse. The window stays open until you close it.
Prints the measured visual-mesh penetration so you can check the number yourself.

    python scripts/view_grasp_final.py
    python scripts/view_grasp_final.py --edge 50
    python scripts/view_grasp_final.py --pinch
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "reports"))
from _grasp_scene_fix import scene_with_table, visual_pen   # noqa: E402
from inmoov_grasp.sim.hand_env import HandEnv               # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", type=float, default=40.0, help="box edge in mm")
    ap.add_argument("--pinch", action="store_true", help="cylinder + thumb-index pinch")
    ap.add_argument("--hold", type=float, default=600.0, help="seconds to keep open")
    a = ap.parse_args()

    if a.pinch:
        edge, y, z, stop, shape = 24.0, 0.058, -0.024, 3, "cylinder"
    else:
        edge, y, z, stop, shape = a.edge, 0.050, -0.026, 6, "box"

    h = edge / 2000.0
    size = (0.012, 0.030, 0.012) if shape == "cylinder" else (h, h, h)
    model = scene_with_table(size, (0.0, y, z), z - h - 0.006, shape=shape)
    env = HandEnv.from_model(model)

    print(f"scene: {shape} {edge:.0f} mm resting on support at y={y:.3f} z={z:+.3f}")
    print("phase 1 — object settles on the support, hand open")

    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 118, -8, 0.30
        op = env.object_pos()
        v.cam.lookat[:] = [float(op[0]), float(op[1]), float(op[2])]

        for _ in range(120):                       # settle
            env.step(2); v.sync(); time.sleep(0.004)

        print("phase 2 — closing with contact cutoff")
        closure = 0.0
        for i in range(1, 49):
            closure = i / 48
            env.set_finger_all(closure) if hasattr(env, "set_finger_all") else env.set_all_fingers(closure)
            for _ in range(11):
                env.step(2); v.sync(); time.sleep(0.004)
            if env.object_contacts() >= stop:
                break

        for _ in range(110):                       # settle into the hold
            env.step(2); v.sync(); time.sleep(0.004)

        pen = visual_pen(env, h)
        print(f"\nclosure      = {closure:.2f}")
        print(f"contacts     = {env.object_contacts()}")
        print(f"visual mesh  = {pen:+.2f} mm  "
              f"({'CLEAR — no interpenetration' if pen < 0 else 'OVERLAP'})")
        print("\nviewer open — orbit with the mouse, close the window when done.")

        t0 = time.time()
        while v.is_running() and time.time() - t0 < a.hold:
            env.step(2); v.sync(); time.sleep(0.004)


if __name__ == "__main__":
    main()
