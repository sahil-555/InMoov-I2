from inmoov_grasp.sim.dataset import generate


def test_generate_writes_dataset(tmp_path):
    n = generate(3, tmp_path, seed=0, w=80, h=60)
    assert n == 3
    assert (tmp_path / "index.json").exists()
    assert len(list(tmp_path.glob("*.npz"))) == 3
