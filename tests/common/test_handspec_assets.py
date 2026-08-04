from inmoov_grasp.common import handspec as hs


def test_servo_is_mg995():
    # the actual build: 6x MG995, ~11 kg*cm stall @ 6 V (~1.08 N*m)
    assert hs.SERVO_MODEL == "MG995"
    assert hs.SERVO_TORQUE_KGCM == 11.0
    assert abs(hs.SERVO_STALL_NM - 1.08) < 0.05


def test_body_mass_prefers_gcode():
    tbl = {"i2_HandCoverV1": {"mass_g": 33.9}}
    assert hs.body_mass("i2_HandCoverV1", tbl) == 33.9


def test_body_mass_estimates_when_missing():
    # 30 cm3 solid * 1.24 * 0.55 = 20.46 g
    assert abs(hs.body_mass("nope", {}, solid_cm3=30.0) - 20.46) < 0.1
