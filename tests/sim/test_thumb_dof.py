import subprocess
import sys
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parents[2]


def test_thumb_has_two_base_dof():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_hand_mjcf.py")], check=True)
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "hand" / "inmoov_i2.xml"))
    for j in ("thumb_cmc_opp", "thumb_cmc_flex"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0
    for a in ("thumb_opp_act", "thumb_cmc_flex_act"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) >= 0
