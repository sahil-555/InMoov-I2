import numpy as np

from inmoov_grasp.grasp.affordance_nim import (affordance_hint, apply_affordance)
from inmoov_grasp.grasp.types import GraspPose
from inmoov_grasp.nim_client import NimClient, NimResponse


def test_affordance_offline_empty():
    assert affordance_hint(np.zeros((8, 8, 3), "uint8"), "cup",
                           client=NimClient(api_key="")) == {}


def test_affordance_parses_fake_vlm():
    class Fake(NimClient):
        def __init__(self):
            super().__init__(api_key="fake")

        def vision_chat(self, *a, **k):
            return NimResponse(ok=True,
                               text='{"grasp_type":"pinch","approach":"side","confidence":0.8}')

    hint = affordance_hint(np.zeros((8, 8, 3), "uint8"), "pen", client=Fake())
    assert hint["grasp_type"] == "pinch"


def test_apply_affordance_pinch_lowers_closure():
    g = GraspPose(closure=1.0, wrist=0.0)
    out = apply_affordance(g, {"grasp_type": "pinch"})
    assert out.closure <= 0.7


def test_apply_affordance_empty_is_noop():
    g = GraspPose(closure=0.9, wrist=0.1)
    assert apply_affordance(g, {}) is g
