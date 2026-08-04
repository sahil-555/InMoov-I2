import subprocess
import sys
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]


def test_total_hand_mass_realistic():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_hand_mjcf.py")], check=True)
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "hand" / "inmoov_i2.xml"))
    total = float(m.body_mass.sum())
    assert 0.12 < total < 0.30   # kg, hand subassembly (gcode-derived)
