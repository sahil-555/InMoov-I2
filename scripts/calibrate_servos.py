"""Per-servo calibration sweep: drive each channel to min/mid/max so you can record
the joint angle <-> PWM endpoints (proposal step 1: verify hand + finger return).

    python scripts/calibrate_servos.py --dry           # rehearse, no hardware
    python scripts/calibrate_servos.py --live --port COM3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inmoov_grasp.hardware.serial_bridge import SerialBridge  # noqa: E402

CHANNELS = 16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--port", default=None)
    ap.add_argument("--settle", type=float, default=0.6)
    args = ap.parse_args()
    dry = not args.live

    with SerialBridge(port=args.port, dry=dry) as br:
        if not dry:
            br.send("H")
        for ch in range(CHANNELS):
            for us in (1000, 1500, 2000):
                br.set_servo(ch, us)
                if not dry:
                    time.sleep(args.settle)
    print(f"mode={'LIVE' if not dry else 'DRY'} swept {CHANNELS} channels x 3 positions "
          f"({len(br.sent)} commands)")
    print("CALIBRATE_OK")


if __name__ == "__main__":
    main()
