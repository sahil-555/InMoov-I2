"""Detection / grasp-decision / end-to-end metrics (pure numpy, no sklearn).

- Detection: IoU + greedy-matched precision/recall/F1 + mAP@0.5 (general, reusable on
  real predicted-vs-GT boxes).
- Grasp decision: accuracy/precision/recall/F1 of the system's graspable-vs-not call
  against the analytic ground truth.
- End-to-end: success rate (over truly-graspable objects), mean retries, latency,
  contact-cutoff rate, and the failure-mode histogram.
"""
from __future__ import annotations

from ..pipeline.types import FAILURE_MODES


def iou(a, b) -> float:
    """IoU of two (x0,y0,x1,y1) boxes."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    ua = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    ub = max(0, bx1 - bx0) * max(0, by1 - by0)
    denom = ua + ub - inter
    return float(inter / denom) if denom > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def detection_metrics(pred_boxes, gt_boxes, iou_thresh: float = 0.5) -> dict:
    """Greedy-match predicted boxes to GT in one image. ``pred_boxes`` may be a list
    of (box, score) or plain boxes."""
    preds = list(pred_boxes)
    if preds and isinstance(preds[0], (list, tuple)) and len(preds[0]) == 2 \
            and not isinstance(preds[0][0], (int, float)):
        preds = sorted(preds, key=lambda p: -p[1])
        preds = [p[0] for p in preds]
    gts = list(gt_boxes)
    matched = set()
    tp = 0
    ious = []
    for pb in preds:
        best, best_j = 0.0, -1
        for j, gb in enumerate(gts):
            if j in matched:
                continue
            v = iou(pb, gb)
            if v > best:
                best, best_j = v, j
        if best >= iou_thresh and best_j >= 0:
            tp += 1
            matched.add(best_j)
            ious.append(best)
    fp = len(preds) - tp
    fn = len(gts) - tp
    out = _prf(tp, fp, fn)
    out["mean_iou"] = sum(ious) / len(ious) if ious else 0.0
    return out


def decision_metrics(predicted, gt) -> dict:
    """Binary graspable-decision metrics over a set of episodes."""
    predicted = [bool(p) for p in predicted]
    gt = [bool(g) for g in gt]
    tp = sum(p and g for p, g in zip(predicted, gt))
    fp = sum(p and not g for p, g in zip(predicted, gt))
    fn = sum((not p) and g for p, g in zip(predicted, gt))
    tn = sum((not p) and (not g) for p, g in zip(predicted, gt))
    out = _prf(tp, fp, fn)
    n = len(gt)
    out["accuracy"] = (tp + tn) / n if n else 0.0
    out["tn"] = tn
    out["n"] = n
    return out


def endtoend_metrics(results) -> dict:
    """Aggregate EpisodeResults into the end-to-end report numbers."""
    n = len(results)
    graspable = [r for r in results if r.meta.get("gt_graspable")]
    attempts = [r for r in results if r.grasp_attempted]
    hist = {m: 0 for m in FAILURE_MODES}
    for r in results:
        hist[r.failure_mode] = hist.get(r.failure_mode, 0) + 1
    cutoffs = [r for r in attempts if r.meta.get("contact_detected")]
    return {
        "n_episodes": n,
        "n_graspable": len(graspable),
        "success_rate_on_graspable": (sum(r.success for r in graspable) / len(graspable)
                                      if graspable else 0.0),
        "overall_success_rate": sum(r.success for r in results) / n if n else 0.0,
        "detection_rate": sum(r.meta.get("detected", False) for r in results) / n if n else 0.0,
        "mean_retries": sum(r.n_retries for r in results) / n if n else 0.0,
        "mean_latency_ms": sum(r.latency_ms for r in results) / n if n else 0.0,
        "contact_cutoff_rate": len(cutoffs) / len(attempts) if attempts else 0.0,
        "failure_modes": hist,
    }


def summarize(results) -> dict:
    """Full per-system summary: grasp-decision quality + end-to-end performance."""
    dec = decision_metrics([r.meta.get("predicted_feasible", False) for r in results],
                           [r.meta.get("gt_graspable", False) for r in results])
    return {"decision": dec, "endtoend": endtoend_metrics(results)}
