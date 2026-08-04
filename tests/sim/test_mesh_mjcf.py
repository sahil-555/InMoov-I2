import subprocess
import sys
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]


def _regen():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_hand_mjcf.py")], check=True)


def test_regen_has_mesh_assets_and_compiles():
    _regen()
    xml = (ROOT / "assets" / "hand" / "inmoov_i2.xml").read_text()
    assert "<asset>" in xml and "palm_visual.obj" in xml
    assert 'type="mesh"' in xml and "palm_collider" in xml
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "hand" / "inmoov_i2.xml"))
    assert m.nmesh >= 6  # palm + 5 fingertips


def test_fingertips_are_mesh_colliders():
    _regen()
    xml = (ROOT / "assets" / "hand" / "inmoov_i2.xml").read_text()
    for i in range(5):
        assert f'mesh="fingertip_{i}"' in xml
