"""Object detection.

Two backends, one ``Detection`` output:
- ``YoloDetector`` — Ultralytics YOLOv8n (6 GB-friendly), weight-gated and lazy so
  the module imports with no checkpoint/network (the build loop never downloads
  weights). Used on hardware.
- ``detections_from_seg`` — the sim backend: turn a MuJoCo segmentation image into
  ``Detection``s with ground-truth masks, bboxes, the canonical 7-d feature vector,
  and (with intrinsics) per-object point clouds. This is what makes the closed loop
  run fully offline.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import bbox_from_mask, extract_features
from .roi import object_points
from .types import Detection, Intrinsics


def detections_from_seg(seg: np.ndarray, depth: np.ndarray,
                        object_geom_ids, intrinsics: Intrinsics | None = None,
                        id_to_label: dict | None = None,
                        min_area: int = 5) -> list[Detection]:
    """Build detections for each object geom id visible in the segmentation image."""
    seg = np.asarray(seg)
    depth = np.asarray(depth, dtype="float32")
    id_to_label = id_to_label or {}
    out: list[Detection] = []
    for gid in object_geom_ids:
        mask = seg == gid
        area = int(mask.sum())
        if area < min_area:
            continue
        feats, _vis = extract_features(mask, depth, min_area=min_area)
        det = Detection(
            label=id_to_label.get(gid, "object"),
            score=1.0,                      # sim ground truth
            bbox=bbox_from_mask(mask),
            obj_id=int(gid),
            mask=mask,
            features=feats,
            points=(object_points(depth, mask, intrinsics)
                    if intrinsics is not None else None),
        )
        out.append(det)
    return out


@dataclass
class YoloDetector:
    """Weight-gated Ultralytics YOLOv8 detector (hardware path)."""
    weights: str | None = None
    conf: float = 0.25
    _model: object | None = None

    def available(self) -> bool:
        return bool(self.weights) and Path(self.weights).exists()

    def load(self):
        if self._model is None:
            if not self.available():
                raise RuntimeError(
                    "YOLOv8 weights not found; set weights to a local .pt (no "
                    "download in the build loop) or use the sim seg backend.")
            from ultralytics import YOLO  # lazy

            self._model = YOLO(self.weights)
        return self._model

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        model = self.load()
        res = model.predict(np.asarray(rgb)[..., ::-1], conf=self.conf, verbose=False)[0]
        out: list[Detection] = []
        names = getattr(model, "names", {})
        for b in res.boxes:
            x0, y0, x1, y1 = (int(v) for v in b.xyxy[0].tolist())
            cls = int(b.cls[0])
            out.append(Detection(label=names.get(cls, str(cls)),
                                 score=float(b.conf[0]),
                                 bbox=(x0, y0, x1, y1)))
        return out
