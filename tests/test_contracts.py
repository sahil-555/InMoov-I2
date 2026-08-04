"""Tests for the integration backbone: perception/grasp/pipeline contracts +
the canonical feature extractor (which the trained MLP depends on)."""
import math

import numpy as np
import pytest

from inmoov_grasp.common.config import get_secret, load_dotenv
from inmoov_grasp.grasp.types import GraspPose
from inmoov_grasp.perception.features import (FEATURE_DIM, bbox_from_mask,
                                              extract_features, mask_from_seg)
from inmoov_grasp.perception.types import Detection, Intrinsics, PerceptionResult
from inmoov_grasp.pipeline.types import EpisodeResult, StageTiming


# --- features ---------------------------------------------------------------
def test_features_visible_object():
    mask = np.zeros((120, 160), dtype=bool)
    mask[40:80, 60:100] = True
    depth = np.full((120, 160), 0.25, dtype="float32")
    f, vis = extract_features(mask, depth)
    assert vis is True
    assert f.shape == (FEATURE_DIM,)
    assert f[-1] == 1.0                       # visible flag
    assert 0.0 < f[0] < 1.0                   # area fraction
    assert abs(f[5] - 0.25 / 0.5) < 1e-5      # mean_depth / DEPTH_SCALE


def test_features_invisible_when_too_small():
    mask = np.zeros((120, 160), dtype=bool)
    mask[0, 0] = True                          # area 1 < MIN_AREA
    depth = np.ones((120, 160), dtype="float32")
    f, vis = extract_features(mask, depth)
    assert vis is False
    assert f[-1] == 0.0


def test_dataset_features_match_canonical():
    """sim.dataset._features must equal perception.features.extract_features."""
    from inmoov_grasp.sim import dataset as ds
    seg = np.zeros((120, 160), dtype=np.int32)
    seg[30:70, 50:90] = 7
    depth = np.full((120, 160), 0.3, dtype="float32")
    f_ds, vis_ds = ds._features({"seg": seg, "depth": depth}, 7)
    f_can, vis_can = extract_features(mask_from_seg(seg, 7), depth, depth_scale=ds.DEPTH_SCALE)
    assert vis_ds == vis_can
    np.testing.assert_allclose(f_ds, f_can)


def test_bbox_from_mask():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 3:8] = True
    assert bbox_from_mask(mask) == (3, 2, 7, 4)
    assert bbox_from_mask(np.zeros((4, 4), bool)) == (0, 0, 0, 0)


# --- intrinsics / deprojection ---------------------------------------------
def test_intrinsics_deproject_centre_pixel():
    intr = Intrinsics(fx=100.0, fy=100.0, cx=80.0, cy=60.0, width=160, height=120)
    depth = np.zeros((120, 160), dtype="float32")
    depth[60, 80] = 0.5                        # the principal-point pixel
    pts = intr.deproject(depth)
    assert pts.shape == (1, 3)
    np.testing.assert_allclose(pts[0], [0.0, 0.0, 0.5], atol=1e-6)


def test_intrinsics_deproject_respects_mask_and_zero_depth():
    intr = Intrinsics(50, 50, 10, 10, 20, 20)
    depth = np.ones((20, 20), dtype="float32")
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:8, 5:8] = True
    pts = intr.deproject(depth, mask=mask)
    assert pts.shape == (9, 3)                 # only masked, positive-depth pixels


# --- detection / perception result -----------------------------------------
def test_detection_geometry():
    d = Detection(label="box", score=0.9, bbox=(10, 20, 30, 40))
    assert d.center == (20.0, 30.0)
    assert d.area == 20 * 20


def test_perception_primary_is_largest():
    small = Detection("a", 0.5, (0, 0, 5, 5))
    big = Detection("b", 0.4, (0, 0, 50, 50))
    pr = PerceptionResult(rgb=np.zeros((4, 4, 3)), depth=np.zeros((4, 4)),
                          detections=[small, big])
    assert pr.primary is big
    empty = PerceptionResult(rgb=np.zeros((4, 4, 3)), depth=np.zeros((4, 4)))
    assert empty.primary is None


# --- grasp pose -------------------------------------------------------------
def test_grasp_pose_clamps_closure_and_wrist():
    from inmoov_grasp.common.handspec import WRIST_RANGE
    g = GraspPose(closure=2.0, wrist=10.0).clamped()
    assert g.closure == 1.0
    assert g.wrist == WRIST_RANGE[1]
    g2 = GraspPose(closure=-1.0, wrist=-10.0).clamped()
    assert g2.closure == 0.0
    assert g2.wrist == WRIST_RANGE[0]


# --- episode result ---------------------------------------------------------
def test_episode_result_stage_accumulates_latency():
    r = EpisodeResult(success=True)
    r.add_stage("perceive", 12.0)
    r.add_stage("grasp", 8.0)
    assert abs(r.latency_ms - 20.0) < 1e-9
    assert len(r.stages) == 2
    assert r.to_dict()["success"] is True


def test_episode_result_rejects_unknown_failure_mode():
    with pytest.raises(ValueError):
        EpisodeResult(success=False, failure_mode="kaboom")


# --- secret loader (never raises, never requires a real key) ----------------
def test_get_secret_missing_returns_none(tmp_path):
    assert get_secret("DEFINITELY_NOT_SET_XYZ", dotenv_path=tmp_path / "nope.env") is None


def test_load_dotenv_parses_kv(tmp_path):
    p = tmp_path / ".env"
    p.write_text('FOO=bar\n# comment\nBAZ="q u x"\n', encoding="utf-8")
    d = load_dotenv(p)
    assert d["FOO"] == "bar"
    assert d["BAZ"] == "q u x"
