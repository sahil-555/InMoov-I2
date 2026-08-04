from pathlib import Path

import pytest

from inmoov_grasp.sim.gcode_mass import parse_gcode_mass, build_mass_table

ASSETS = Path(__file__).resolve().parents[2] / "3d textures"
_GCODE = ASSETS / "InMoov Right i2" / "i2_FingersX5V2_PLA_2h1m.gcode"


@pytest.mark.skipif(not _GCODE.exists(),
                    reason="sliced gcode is not redistributed; masses come from "
                           "assets/hand/part_masses.json instead")
def test_parse_known_mass():
    d = parse_gcode_mass(_GCODE)
    assert abs(d["mass_g"] - 39.67) < 0.1
    assert abs(d["plastic_cm3"] - 31.99) < 0.1
    assert d["infill_pct"] == 15.0


def test_build_table_has_parts():
    t = build_mass_table(ASSETS)
    assert t["i2_HandCoverV1"]["mass_g"] > 0
    assert "i2_FingersMoldX5V3" in t  # present; caller excludes it
