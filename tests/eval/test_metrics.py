from inmoov_grasp.eval.metrics import (decision_metrics, detection_metrics,
                                       endtoend_metrics, iou, summarize)
from inmoov_grasp.pipeline.types import EpisodeResult


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (0, 0, 5, 10)) - 0.5) < 1e-9


def test_detection_metrics_perfect_and_fp():
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    perfect = detection_metrics(gt, gt)
    assert perfect["precision"] == 1.0 and perfect["recall"] == 1.0
    withfp = detection_metrics(gt + [(100, 100, 110, 110)], gt)
    assert withfp["fp"] == 1 and withfp["recall"] == 1.0


def test_decision_metrics_confusion():
    pred = [True, True, False, False]
    gt = [True, False, True, False]
    m = decision_metrics(pred, gt)
    assert m["tp"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tn"] == 1
    assert m["accuracy"] == 0.5


def _ep(success, gt, pred, fm="none", detected=True, attempted=True, contact=False,
        retries=0, lat=10.0):
    r = EpisodeResult(success=success, failure_mode=fm, grasp_attempted=attempted,
                      n_retries=retries)
    r.latency_ms = lat
    r.meta = {"gt_graspable": gt, "predicted_feasible": pred, "detected": detected,
              "contact_detected": contact}
    return r


def test_endtoend_and_summarize():
    results = [
        _ep(True, True, True, contact=True),
        _ep(False, False, False, fm="infeasible", attempted=False),
        _ep(True, True, True),
        _ep(False, True, False, fm="not_detected", detected=False, attempted=False),
    ]
    e = endtoend_metrics(results)
    assert e["n_episodes"] == 4 and e["n_graspable"] == 3
    assert abs(e["success_rate_on_graspable"] - 2 / 3) < 1e-9
    assert e["detection_rate"] == 0.75
    assert e["failure_modes"]["infeasible"] == 1
    assert e["failure_modes"]["not_detected"] == 1
    s = summarize(results)
    assert "decision" in s and "endtoend" in s
