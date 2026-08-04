"""Monocular metric depth.

On hardware, depth comes from Depth-Anything-V2 (ViT-S, ~6 GB-friendly), which is
relative/up-to-scale; metric scale is recovered from the known table-plane distance
(``configs/camera.yaml: table_plane_ref_mm``). In sim, depth is already metric
(MuJoCo depth buffer), so ``DepthEstimator`` is the hardware path only and is
weight-gated: it imports without the checkpoint and reports ``available() == False``
rather than crashing the pipeline.

The metric-scale helpers are pure numpy and run offline (and on sim depth).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class DepthEstimator:
    """Weight-gated Depth-Anything-V2 wrapper. ``model_path`` points at a local
    checkpoint; with none present the estimator is unavailable (no network download
    inside the build loop) and the sim path supplies depth instead."""
    model_path: str | None = None
    device: str | None = None
    _model: object | None = None

    def available(self) -> bool:
        return bool(self.model_path) and Path(self.model_path).exists()

    def load(self):
        if self._model is not None:
            return self._model
        if not self.available():
            raise RuntimeError(
                "Depth-Anything-V2 checkpoint not found; set model_path to a local "
                "ckpt (no download in the build loop) or use the sim depth path.")
        import torch  # lazy

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = torch.load(self.model_path, map_location=self.device)
        return self._model

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        """Relative (up-to-scale) inverse-depth map. Call ``to_metric`` after."""
        model = self.load()
        import torch

        with torch.no_grad():
            x = torch.from_numpy(np.asarray(rgb, "float32") / 255.0)
            x = x.permute(2, 0, 1).unsqueeze(0).to(self.device)
            out = model(x) if callable(model) else model["model"](x)
        return out.squeeze().cpu().numpy().astype("float32")


def to_metric_from_plane(rel_depth: np.ndarray, plane_mask: np.ndarray,
                         table_distance_m: float) -> np.ndarray:
    """Scale a relative-depth map so the median over the table-plane pixels equals
    the measured table distance. Returns a metric-depth map (m)."""
    rel = np.asarray(rel_depth, dtype="float32")
    med = float(np.median(rel[np.asarray(plane_mask, dtype=bool)]))
    if med == 0:
        raise ValueError("zero median relative depth over plane mask")
    return rel * (table_distance_m / med)


def to_metric_from_reference(rel_depth: np.ndarray, ref_rel: float,
                             ref_metric_m: float) -> np.ndarray:
    """Scale relative depth by a single (relative, metric) reference correspondence."""
    if ref_rel == 0:
        raise ValueError("zero reference relative depth")
    return np.asarray(rel_depth, dtype="float32") * (ref_metric_m / ref_rel)
