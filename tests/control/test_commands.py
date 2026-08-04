from inmoov_grasp.control.commands import (channel_map, closure_to_commands,
                                           pose_to_commands)
from inmoov_grasp.common.jointstate import JointState


def test_channel_map_hardware_order():
    ch = channel_map()
    assert ch == {"pinky": 0, "ring": 1, "middle": 2, "index": 3, "thumb": 4,
                  "wrist": 5, "thumb_opp": 6, "thumb_cmc_flex": 7}


def test_closure_commands_count_and_bounds():
    cmds = closure_to_commands(0.5)
    assert len(cmds) == 6                       # 5 finger tendons + wrist
    for ch, pwm in cmds:
        assert 500 <= pwm <= 2500


def test_more_closure_means_more_pwm():
    lo = dict(closure_to_commands(0.0))
    hi = dict(closure_to_commands(1.0))
    for f in range(5):                           # finger channels 0..4
        assert hi[f] > lo[f]


def test_pose_to_commands_matches_curled():
    js = JointState.curled(0.3)
    assert len(pose_to_commands(js)) == 6
