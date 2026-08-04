from inmoov_grasp.control.sim2real import (build_calibration, hall_to_closure,
                                           load_calibration, save_calibration)
from inmoov_grasp.hardware.serial_bridge import SerialBridge


def test_serial_query_and_hall_dry():
    br = SerialBridge(dry=True)
    assert br.query("A") is None              # dry: no hardware reply
    assert "A" in br.sent
    assert br.read_hall() is None


def test_build_calibration_monotonic_and_roundtrip(tmp_path):
    cal = build_calibration(steps=4)
    assert set(cal) == {"pinky", "ring", "middle", "index", "thumb"}
    for name, row in cal.items():
        assert len(row["closure"]) == len(row["hall"]) == len(row["pwm"]) == 4
        assert row["hall"][-1] > row["hall"][0]      # more closure -> more Hall angle
        assert row["pwm"][-1] > row["pwm"][0]        # more closure -> higher PWM
    # decode a mid Hall reading back to ~mid closure
    mid_hall = cal["index"]["hall"][2]
    c = hall_to_closure(cal, "index", mid_hall)
    assert abs(c - cal["index"]["closure"][2]) < 0.2

    p = save_calibration(cal, tmp_path / "cal.json")
    assert load_calibration(p)["index"]["pwm"] == cal["index"]["pwm"]
