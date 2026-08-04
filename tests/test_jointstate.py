from inmoov_grasp.common.handspec import get_finger
from inmoov_grasp.common.jointstate import JointState


def test_zeros():
    js = JointState.zeros()
    assert js.wrist == 0.0
    assert js.fingers["index"] == [0.0, 0.0, 0.0]


def test_json_roundtrip():
    js = JointState.curled(0.5)
    js2 = JointState.from_json(js.to_json())
    assert js2.wrist == js.wrist
    assert js2.fingers == js.fingers


def test_curled_full_hits_limits():
    js = JointState.curled(1.0)
    expected = [hi for _, hi in get_finger("index").joint_limits]
    assert js.fingers["index"] == expected


def test_clamped_respects_limits():
    js = JointState(wrist=0.0, fingers={"index": [99, 99, 99]})
    clamped = js.clamped()
    expected = [hi for _, hi in get_finger("index").joint_limits]
    assert clamped.fingers["index"] == expected
