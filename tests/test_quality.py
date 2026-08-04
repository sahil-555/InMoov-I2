from inmoov_grasp.grasp.quality import QualityWeights, grasp_quality


def test_perfect_grasp_hits_weight_sum():
    assert abs(grasp_quality(1, 1, 1) - 0.95) < 1e-9


def test_zero_grasp():
    assert grasp_quality(0, 0, 0) == 0.0


def test_inputs_clamped_to_unit():
    assert abs(grasp_quality(5, 5, 5) - 0.95) < 1e-9


def test_alignment_weight():
    assert abs(grasp_quality(1, 0, 0) - 0.5) < 1e-9


def test_custom_weights():
    w = QualityWeights(align=1.0, contact=0.0, closure=0.0)
    assert grasp_quality(0.4, 9, 9, w) == 0.4
