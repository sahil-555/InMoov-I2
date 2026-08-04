"""Run the pipeline's control path end-to-end — the digital/physical switch.

Tendon-driven hand: ONE MG995 (in the forearm) flexes each finger via its tendon;
the spring returns it. So the control output is 5 finger servos + 1 wrist = 6 servos.

    python scripts/run_live.py --close 0.6          # dry: records servo commands
    python scripts/run_live.py --live --port COM3   # arms real servos

Needs only stdlib + the pure inmoov_grasp modules (no torch/mujoco).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inmoov_grasp.common.jointstate import JointState  # noqa: E402
from inmoov_grasp.control.commands import channel_map, pose_to_commands  # noqa: E402
from inmoov_grasp.hardware.serial_bridge import SerialBridge  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="arm real servos (default is dry)")
    ap.add_argument("--port", default=None, help="serial port for --live, e.g. COM3")
    ap.add_argument("--close", type=float, default=0.6, help="grasp closure fraction 0..1")
    args = ap.parse_args()
    dry = not args.live

    chmap = channel_map()
    js = JointState.curled(args.close)
    cmds = pose_to_commands(js, chmap)

    with SerialBridge(port=args.port, dry=dry) as br:
        if not dry:
            br.send("H")
        for ch, us in cmds:
            br.set_servo(ch, us)

    print(f"mode={'LIVE' if not dry else 'DRY'}  close={args.close}  "
          f"-> {len(cmds)} servo commands (5 finger tendons + wrist)")
    for line in br.sent:
        print("  ", line)
    print("RUN_LIVE_OK")


if __name__ == "__main__":
    main()
