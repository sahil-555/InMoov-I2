"""Live MuJoCo viewer — watch the InMoov i2 hand grasp in real time.

Builds a scene (hand + one object placed in the reachable zone), opens the
interactive viewer, and runs the grasp phases on-screen: settle (gravity off) ->
ramp fingers closed -> enable gravity and hold -> optional shake. Orbit/pan/zoom
with the mouse; the window stays open until you close it.

    python scripts/view_sim.py
    python scripts/view_sim.py --shape sphere --size 0.014 --pos 0 0.05 0 --close 1.0
    python scripts/view_sim.py --shake          # add the stability perturbation
    python scripts/view_sim.py --free           # no auto-grasp; you drive via the
                                                #   viewer's Control panel
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inmoov_grasp.sim.scene import make_scene  # noqa: E402
from inmoov_grasp.sim.hand_env import HandEnv   # noqa: E402

# Contact-material presets (sliding friction). Silicone = the planned grippy pads.
MATERIALS = {"silicone": 2.0, "rubber": 2.5, "pla": 0.4, "tpu": 1.6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="box", choices=("box", "sphere", "cylinder"))
    ap.add_argument("--size", type=float, default=0.028, help="object half-extent (m)")
    ap.add_argument("--pos", type=float, nargs=3, default=[0.0, 0.07, 0.0],
                    metavar=("X", "Y", "Z"), help="object position (m)")
    ap.add_argument("--pinch", action="store_true",
                    help="pinch demo: oppose thumb + flex thumb/index to meet pads (no object)")
    ap.add_argument("--close", type=float, default=1.0, help="grasp closure 0..1")
    ap.add_argument("--shake", action="store_true", help="add lateral shake after grasp")
    ap.add_argument("--free", action="store_true",
                    help="no auto-grasp; drive actuators from the viewer Control panel")
    ap.add_argument("--material", default="silicone",
                    choices=tuple(MATERIALS), help="fingertip/contact material (sets grip friction)")
    a = ap.parse_args()

    s = a.size
    m = make_scene(shape=a.shape, size=(s, s, s), pos=tuple(a.pos))
    m.geom_friction[:, 0] = MATERIALS[a.material]   # swap contact material/grip
    env = HandEnv.from_model(m)
    d = env.data
    bid = m.body("object").id if env.has_object() else None

    # phase boundaries in sim steps
    SETTLE, CLOSE, HOLD = 120, 220, 600
    SHAKE = 240 if a.shake else 0
    grav = m.opt.gravity.copy()
    m.opt.gravity[:] = 0.0          # start gravity-off so the object doesn't pre-fall

    print(f"viewer: {a.shape} size={s} pos={a.pos} close={a.close} "
          f"{'free-drive' if a.free else 'auto-grasp'}{' +shake' if a.shake else ''}")
    print("mouse: orbit=drag  pan=shift+drag  zoom=scroll  |  close window to quit")

    with mujoco.viewer.launch_passive(m, d) as v:
        k = 0
        while v.is_running():
            t0 = time.time()
            if a.pinch:                                  # thumb<->index pinch demo
                env.pinch(min(1.0, k / CLOSE))           # held thumb<->index pinch
            elif not a.free:
                if k < SETTLE:
                    env.set_all_fingers(0.0)
                elif k < SETTLE + CLOSE:
                    frac = a.close * (k - SETTLE) / CLOSE
                    env.set_all_fingers(frac)
                elif k == SETTLE + CLOSE:
                    m.opt.gravity[:] = grav            # load the grasp
                elif a.shake and bid is not None and SETTLE + CLOSE + HOLD <= k < SETTLE + CLOSE + HOLD + SHAKE:
                    j = k - (SETTLE + CLOSE + HOLD)
                    d.xfrc_applied[bid][0] = 0.25 * (1.0 if (j // 20) % 2 == 0 else -1.0)
                elif bid is not None:
                    d.xfrc_applied[bid][0] = 0.0
            mujoco.mj_step(m, d)
            v.sync()
            k += 1
            dt = m.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
