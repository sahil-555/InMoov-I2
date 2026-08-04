import numpy as np
from inmoov_grasp.sim.hand_env import HandEnv


def test_flex_and_spring_return():
    env = HandEnv()
    z_open = env.fingertip("index")[2]
    env.settle(1.0); z_closed = env.fingertip("index")[2]
    env.settle(0.0); z_back = env.fingertip("index")[2]
    # mesh model: the fingertip now rests on the palm at full curl (realistic
    # backstop), so the curl range is ~7 mm rather than the primitive model's larger swing
    assert z_closed < z_open - 0.005           # tendon flexes finger
    assert z_back > z_closed + 0.005           # spring returns it
    assert abs(env.hall("index_mcp_hall")) < 0.05  # released ~0 rad
