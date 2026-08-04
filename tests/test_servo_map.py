import math

from inmoov_grasp.control.servo_map import ServoCal, angle_to_pwm, pwm_to_angle


def test_endpoints():
    c = ServoCal(0.0, math.pi / 2)
    assert angle_to_pwm(c, 0.0) == 500
    assert angle_to_pwm(c, math.pi / 2) == 2500


def test_midpoint():
    c = ServoCal(0.0, math.pi / 2)
    assert abs(angle_to_pwm(c, math.pi / 4) - 1500) <= 1


def test_clamps_out_of_range():
    c = ServoCal(0.0, math.pi / 2)
    assert angle_to_pwm(c, 99) == 2500
    assert angle_to_pwm(c, -99) == 500


def test_invert():
    c = ServoCal(0.0, math.pi / 2, invert=True)
    assert angle_to_pwm(c, 0.0) == 2500


def test_roundtrip():
    c = ServoCal(0.0, math.pi / 2)
    a = pwm_to_angle(c, angle_to_pwm(c, 0.5))
    assert abs(a - 0.5) < 0.01


def test_slack_trims_travel():
    c = ServoCal(0.0, math.pi / 2, slack_rad=0.1)
    assert angle_to_pwm(c, 0.0) > 500  # commanded past safe lo gets clamped inward
