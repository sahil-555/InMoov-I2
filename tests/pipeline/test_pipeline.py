from inmoov_grasp.grasp.analytic import load_feasibility
from inmoov_grasp.pipeline.run import GraspPipeline, sample_scene_params
from inmoov_grasp.pipeline.types import EpisodeResult


def test_full_episode_on_graspable_object():
    p = GraspPipeline(feas_model=None)        # analytic reasoning (no ckpt needed)
    r = p.run_episode({"shape": "box", "size": (0.012, 0.012, 0.012),
                       "pos": (0.0, 0.05, 0.0)})
    assert isinstance(r, EpisodeResult)
    assert r.grasp_attempted is True
    assert r.n_detections >= 1
    assert {s.name for s in r.stages} == {"perceive", "reason", "execute"}
    assert r.latency_ms > 0
    assert r.meta["gt_graspable"] is True


def test_out_of_workspace_not_grasped():
    p = GraspPipeline()
    r = p.run_episode({"shape": "box", "size": (0.012, 0.012, 0.012),
                       "pos": (0.3, 0.05, 0.0)})
    assert r.success is False
    assert r.meta["gt_graspable"] is False
    assert r.failure_mode in ("infeasible", "not_detected")


def test_scripted_has_no_perception():
    p = GraspPipeline(perceive=False, reason=False)
    r = p.run_episode({"shape": "box", "size": (0.05, 0.05, 0.05),
                       "pos": (0.0, 0.05, 0.0)})
    assert r.n_detections == 0
    assert r.grasp_attempted is True          # attempts blindly


def test_run_many_and_sampler():
    scenes = sample_scene_params(4, seed=2)
    assert len(scenes) == 4
    results = GraspPipeline().run_many(scenes)
    assert len(results) == 4
    assert all(isinstance(r, EpisodeResult) for r in results)


def test_multiple_objects_grasping():
    p = GraspPipeline(feas_model=None)
    # Spawns two objects. Target is object_0 (the box). The distractor is offset
    # laterally (x=0.03) so the real-size fingers (reaching y~0.15) don't occlude
    # it from the top-down workspace camera — an object directly under a finger
    # is legitimately invisible to that camera.
    params = {
        "objects": [
            {"shape": "box", "size": (0.012, 0.012, 0.012), "pos": (0.0, 0.05, 0.0), "mass": 0.05},
            {"shape": "cylinder", "size": (0.01, 0.01, 0.01), "pos": (0.03, 0.07, 0.0), "mass": 0.05},
        ],
        "target_index": 0
    }
    r = p.run_episode(params)
    assert isinstance(r, EpisodeResult)
    assert r.grasp_attempted is True
    assert r.n_detections >= 2  # both should be perceived
    assert r.grasp.target_name == "object_0"
    assert r.meta["target_name"] == "object_0"
    assert r.meta["multiple_objects"] == 2
