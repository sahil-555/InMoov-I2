import mujoco

from inmoov_grasp.eval.baselines import build_systems
from inmoov_grasp.eval.robustness import (clutter_sweep, make_clutter_scene,
                                          noise_sweep, reach_sweep, size_sweep)
from inmoov_grasp.pipeline.run import sample_scene_params
from inmoov_grasp.pipeline.types import EpisodeResult
from inmoov_grasp.sim.scene import make_scene


def test_build_systems_has_all_four():
    systems = build_systems()
    assert set(systems) == {"full", "scripted", "detect_only", "pose_no_feedback"}


def test_each_system_runs_one_episode():
    scene = {"shape": "box", "size": (0.012, 0.012, 0.012), "pos": (0.0, 0.05, 0.0)}
    for name, sys_ in build_systems().items():
        r = sys_.run_episode(scene)
        assert isinstance(r, EpisodeResult)
    # scripted has no perception
    assert build_systems()["scripted"].run_episode(scene).meta["detected"] is False


def test_make_clutter_scene_adds_geoms():
    base = make_scene()  # carries the mesh asset dict so meshdir resolves
    target = {"shape": "box", "size": (0.012, 0.012, 0.012), "pos": (0.0, 0.05, 0.0)}
    cluttered = make_clutter_scene(target, [
        {"shape": "box", "size": (0.01, 0.01, 0.01), "pos": (0.02, 0.05, 0.0)}])
    assert cluttered.ngeom > base.ngeom


def test_sweeps_return_levels():
    scenes = sample_scene_params(3, seed=5)
    sys_ = build_systems()["full"]
    assert len(size_sweep(sys_, scenes, scales=(1.0, 1.5))) == 2
    assert len(reach_sweep(sys_, scenes, shifts=(0.0, 0.1))) == 2
    assert len(noise_sweep(sys_, scenes, sigmas=(0.0, 0.05))) == 2
    cl = clutter_sweep(sys_, scenes, counts=(0, 2))
    assert len(cl) == 2 and all("success_rate_on_graspable" in lvl for lvl in cl)
    assert sys_.depth_noise == 0.0           # noise_sweep restores state
