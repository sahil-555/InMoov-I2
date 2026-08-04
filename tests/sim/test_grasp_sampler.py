from inmoov_grasp.sim.grasp_sampler import analytic_graspable, simulate_grasp


def test_small_in_range_graspable():
    assert simulate_grasp(size=(0.012, 0.012, 0.012))["success"] is True


def test_large_not_graspable():
    assert simulate_grasp(size=(0.05, 0.05, 0.05))["success"] is False


def test_out_of_workspace_fails():
    assert simulate_grasp(size=(0.012, 0.012, 0.012), pos=(0.0, 0.20, 0.0))["success"] is False


def test_max_half_reported():
    assert simulate_grasp(size=(0.01, 0.02, 0.015))["max_half_mm"] == 20.0


def test_analytic_helper():
    assert analytic_graspable((0.01, 0.01, 0.01), (0.0, 0.05, 0.0)) is True
    assert analytic_graspable((0.03, 0.03, 0.03), (0.0, 0.05, 0.0)) is False
