import math

from inmoov_grasp.common import handspec as hs


def test_link_lengths_pin_to_pin():
    # Kinematic links are HINGE-TO-HINGE: the pin-bore separation on the printed
    # parts, NOT the parts' overall envelope. The earlier 43/32/17 values were the
    # part envelopes (50/39/22 mm less the clevis overlap) and ran ~6 mm long per
    # link, which left every clevis seated past its pin rather than concentric
    # with it -- visible as mispositioned joints in the rendered hand.
    import pytest
    assert hs.LINKS == pytest.approx((0.03703, 0.02610, 0.01231))


def test_five_named_fingers():
    assert len(hs.FINGERS) == 5
    assert set(hs.FINGER_NAMES) == {"thumb", "index", "middle", "ring", "pinky"}


def test_get_finger():
    assert hs.get_finger("index").name == "index"


def test_unknown_finger_raises():
    import pytest
    with pytest.raises(KeyError):
        hs.get_finger("toe")


def test_forward_is_unit_vector():
    for f in hs.FINGERS:
        fx, fy, fz = f.forward
        assert abs(fx * fx + fy * fy + fz * fz - 1.0) < 1e-9


def test_thumb_is_opposed():
    assert abs(hs.get_finger("thumb").yaw) > 0.1  # non-zero yaw => opposition


def test_clamp_joint():
    f = hs.get_finger("index")
    assert hs.clamp_joint(f, 0, 99) == f.joint_limits[0][1]
    assert hs.clamp_joint(f, 0, -99) == f.joint_limits[0][0]


def test_hardware_intel():
    # fitted hardware: 5 finger tendon servos + 1 wrist, 5 fingertip Hall modules
    assert hs.SERVO_COUNT == 6
    assert hs.SERVO_MODEL == "MG995"   # the user's actual build (6x MG995)
    assert hs.HALL_SENSOR == "SS49E"
    assert hs.HALL_COUNT == 5
    assert hs.MOTORS_IN_ARM is True
    assert hs.TENDON_PER_FINGER is True


def test_springs_rest_extended():
    assert hs.SPRING_REF == 0.0
    assert hs.SPRING_STIFFNESS > 0.0
