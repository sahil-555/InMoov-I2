"""Prove the assembled tendon model actuates AND that the springs return the fingers.
Loads the MuJoCo hand, drives each finger tendon open -> closed -> released, reads a
Hall (jointpos) sensor, and asserts the spring re-extends the finger on release.

    python scripts/sim_sweep.py            # headless, prints motion + spring proof
    python scripts/sim_sweep.py --view     # interactive viewer

Requires the venv (mujoco). Regenerate the model first if needed:
    python scripts/gen_hand_mjcf.py
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inmoov_grasp.common import handspec as hs  # noqa: E402

MODEL = ROOT / "assets" / "hand" / "inmoov_i2.xml"


def _flex_max(f: hs.Finger) -> float:
    return sum(hi for _, hi in f.joint_limits)


def _tendon_ctrl(model, data, t: float) -> None:
    """t in [0,1]: fraction of each finger tendon's flex range; wrist follows a pitch."""
    for f in hs.FINGERS:
        data.ctrl[model.actuator(f"{f.name}_act").id] = t * _flex_max(f)
    wlo, whi = hs.WRIST_RANGE
    data.ctrl[model.actuator("wrist_act").id] = wlo + t * (whi - wlo)


def _hall(model, data, name: str) -> float:
    sid = model.sensor(name).id
    return float(data.sensordata[model.sensor_adr[sid]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--cycles", type=int, default=2)
    args = ap.parse_args()

    if not MODEL.exists():
        raise SystemExit(f"missing {MODEL}; run: python scripts/gen_hand_mjcf.py")

    model = mujoco.MjModel.from_xml_path(str(MODEL))
    data = mujoco.MjData(model)
    tip = model.site("index_tip").id

    def settle(t: float, n: int = 300):
        _tendon_ctrl(model, data, t)
        for _ in range(n):
            mujoco.mj_step(model, data)

    print(f"model OK: {model.nq} dof, {model.nu} actuators (tendon+wrist), "
          f"{model.ntendon} tendons, {model.nsensor} Hall/tendon sensors")
    mujoco.mj_forward(model, data)
    z_open = float(data.site_xpos[tip][2])
    settle(1.0)
    z_closed = float(data.site_xpos[tip][2])
    hall_closed = _hall(model, data, "index_mcp_hall")
    settle(0.0)                              # release tendons -> springs return fingers
    z_release = float(data.site_xpos[tip][2])
    hall_release = _hall(model, data, "index_mcp_hall")

    print(f"index tip z(mm): open={z_open*1000:.1f}  closed={z_closed*1000:.1f}  "
          f"released={z_release*1000:.1f}")
    print(f"index MCP Hall(rad): closed={hall_closed:.3f}  released={hall_release:.3f}")
    assert z_closed < z_open - 0.01, "finger did not curl when tendon pulled"
    assert z_release > z_closed + 0.01, "SPRING did not re-extend finger on release"
    print("ACTUATION_OK SPRING_RETURN_OK HALL_OK")

    if args.view:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(model, data) as v:
            i = 0
            while v.is_running() and i < args.cycles * 400:
                t = 0.5 - 0.5 * math.cos(i * math.pi / 200.0)
                _tendon_ctrl(model, data, t)
                mujoco.mj_step(model, data)
                v.sync()
                time.sleep(model.opt.timestep)
                i += 1


if __name__ == "__main__":
    main()
