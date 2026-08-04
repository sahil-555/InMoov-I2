import math

from inmoov_grasp.common.handspec import LINKS, get_finger
from inmoov_grasp.control.kinematics import finger_chain, fingertip


def test_straight_finger_extends_along_forward():
    f = get_finger("index")
    tip = fingertip(f, (0.0, 0.0, 0.0))
    bx, by, bz = f.base
    assert abs(tip[0] - bx) < 1e-9
    assert abs(tip[1] - (by + sum(LINKS))) < 1e-9
    assert abs(tip[2] - bz) < 1e-9


def test_full_mcp_curl_drops_tip_by_total_length():
    f = get_finger("index")
    tip = fingertip(f, (math.pi / 2, 0.0, 0.0))
    bx, by, bz = f.base
    assert abs(tip[1] - by) < 1e-9
    assert abs(tip[2] - (bz - sum(LINKS))) < 1e-9


def test_chain_has_base_plus_three_joints():
    # a normal finger has 3 phalanges -> base + 3 joints = 4 chain points
    assert len(finger_chain(get_finger("middle"), (0.0, 0.0, 0.0))) == 4
    # the i2 thumb has only 2 phalanges -> base + 2 joints = 3 chain points
    assert len(finger_chain(get_finger("thumb"), (0.0, 0.0))) == 3


def test_wrong_angle_count_raises():
    import pytest
    with pytest.raises(ValueError):
        fingertip(get_finger("index"), (0.0, 0.0))


def test_wrist_rotation_changes_tip():
    f = get_finger("middle")
    a = fingertip(f, (0.0, 0.0, 0.0), wrist=0.0)
    b = fingertip(f, (0.0, 0.0, 0.0), wrist=0.5)
    assert abs(a[2] - b[2]) > 1e-3  # pitching the wrist moves the tip in z
