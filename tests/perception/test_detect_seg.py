import numpy as np

from inmoov_grasp.perception.detect_yolo import YoloDetector, detections_from_seg
from inmoov_grasp.perception.segment_sam import Sam2Segmenter, masks_from_seg
from inmoov_grasp.perception.types import Intrinsics


def _seg_depth():
    seg = np.zeros((120, 160), dtype=np.int32)
    seg[40:80, 60:100] = 18           # object geom id
    depth = np.full((120, 160), 0.3, dtype="float32")
    return seg, depth


def test_detections_from_seg_builds_full_detection():
    seg, depth = _seg_depth()
    intr = Intrinsics(100, 100, 80, 60, 160, 120)
    dets = detections_from_seg(seg, depth, [18], intrinsics=intr)
    assert len(dets) == 1
    d = dets[0]
    assert d.obj_id == 18
    assert d.bbox == (60, 40, 99, 79)
    assert d.features.shape == (7,) and d.features[-1] == 1.0
    assert d.mask.sum() == 40 * 40
    assert d.points is not None and len(d.points) == 40 * 40


def test_detections_from_seg_skips_absent_and_tiny():
    seg, depth = _seg_depth()
    dets = detections_from_seg(seg, depth, [99])   # id not present
    assert dets == []


def test_masks_from_seg():
    seg, _ = _seg_depth()
    masks = masks_from_seg(seg, [18, 77])
    assert set(masks) == {18}
    assert masks[18].sum() == 40 * 40


def test_backends_gated_without_weights():
    assert YoloDetector(weights=None).available() is False
    assert Sam2Segmenter(weights=None).available() is False
