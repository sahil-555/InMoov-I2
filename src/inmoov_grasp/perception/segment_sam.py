"""Instance segmentation.

- ``masks_from_seg`` — sim backend: exact instance masks straight from the MuJoCo
  segmentation image (ground truth).
- ``Sam2Segmenter`` — SAM2 tiny (weight-gated, lazy) for the hardware path: prompt
  with detection boxes to get masks. Imports with no checkpoint; the build loop
  never downloads weights.
- ``grabcut_mask`` — a classical, dependency-light fallback that refines a box into
  a mask with no learned weights at all (cv2 GrabCut), so the real path still
  degrades gracefully if SAM2 is unavailable.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def masks_from_seg(seg: np.ndarray, object_geom_ids) -> dict[int, np.ndarray]:
    """Boolean instance mask per object geom id present in the segmentation image."""
    seg = np.asarray(seg)
    return {int(gid): (seg == gid) for gid in object_geom_ids if (seg == gid).any()}


def grabcut_mask(rgb: np.ndarray, bbox: tuple[int, int, int, int],
                 iters: int = 3) -> np.ndarray:
    """Classical foreground mask inside a bbox via GrabCut (no learned weights)."""
    import cv2

    rgb = np.asarray(rgb)
    bgr = rgb[..., ::-1].copy() if rgb.ndim == 3 else cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    x0, y0, x1, y1 = bbox
    rect = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    cv2.grabCut(bgr, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))


@dataclass
class Sam2Segmenter:
    """Weight-gated SAM2 wrapper (hardware path)."""
    weights: str | None = None
    _model: object | None = None

    def available(self) -> bool:
        return bool(self.weights) and Path(self.weights).exists()

    def load(self):
        if self._model is None:
            if not self.available():
                raise RuntimeError(
                    "SAM2 checkpoint not found; set weights to a local ckpt (no "
                    "download in the build loop) or use the sim/GrabCut backend.")
            from sam2.build_sam import build_sam2  # lazy
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self._model = SAM2ImagePredictor(build_sam2(self.weights))
        return self._model

    def segment(self, rgb: np.ndarray, boxes: list[tuple[int, int, int, int]]):
        model = self.load()
        model.set_image(np.asarray(rgb))
        masks = []
        for box in boxes:
            m, _scores, _ = model.predict(box=np.array(box), multimask_output=False)
            masks.append(np.asarray(m[0], dtype=bool))
        return masks
