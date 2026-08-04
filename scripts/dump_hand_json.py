"""Dump viewer/hand.json from handspec.py so the Three.js viewer is built from the
same source of truth as the MuJoCo model and the FK. Pure stdlib (json).
    python scripts/dump_hand_json.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inmoov_grasp.common import handspec as hs  # noqa: E402


def build() -> dict:
    return {
        "units": "metres / radians",
        "wrist_range": list(hs.WRIST_RANGE),
        "palm_half": list(hs.PALM_HALF),
        "palm_center": list(hs.PALM_CENTER),
        "forearm_half": list(hs.FOREARM_HALF),
        "forearm_center": list(hs.FOREARM_CENTER),
        "fingers": [
            {
                "name": f.name,
                "base": list(f.base),
                "yaw": f.yaw,
                "forward": list(f.forward),
                "links": list(f.links),
                "joint_limits": [list(l) for l in f.joint_limits],
            }
            for f in hs.FINGERS
        ],
        # 2-DOF opposable thumb base (matches the MJCF actuated joints)
        "thumb_base": {
            "opp_joint": "thumb_cmc_opp",
            "opp_range": list(hs.THUMB_CMC_OPP_RANGE),
            "flex_joint": "thumb_cmc_flex",
            "flex_range": list(hs.THUMB_CMC_FLEX_RANGE),
        },
        "meshes": ["palm_visual"] + [f"fingertip_{i}" for i in range(5)],
    }


def main() -> None:
    out = ROOT / "viewer" / "hand.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(), indent=2), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
