from inmoov_grasp.sim.scene import make_scene
from inmoov_grasp.sim.domain_random import randomize


def test_seed_deterministic_and_varies():
    a = randomize(make_scene(), seed=1)
    b = randomize(make_scene(), seed=1)
    c = randomize(make_scene(), seed=2)
    assert a == b
    assert a != c
