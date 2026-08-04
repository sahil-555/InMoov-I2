"""Webcam capture + checkerboard intrinsic calibration.

``OpenCVCamera`` lazily opens a real device only when ``read()`` is called, so the
module imports and the pipeline constructs with no camera attached (sim path). The
checkerboard calibration recovers ``Intrinsics`` from a set of views per
``configs/camera.yaml`` (cols/rows/square_mm).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..common.config import load_yaml, repo_root
from ..perception.types import Intrinsics


@dataclass
class OpenCVCamera:
    device: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    _cap: object | None = None

    def open(self) -> "OpenCVCamera":
        import cv2

        cap = cv2.VideoCapture(self.device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not cap.isOpened():
            raise RuntimeError(f"could not open camera device {self.device}")
        self._cap = cap
        return self

    def read(self) -> np.ndarray:
        """Grab one frame as an RGB ndarray (opens the device on first call)."""
        import cv2

        if self._cap is None:
            self.open()
        ok, bgr = self._cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()


def intrinsics_from_config(path: str | None = None) -> Intrinsics | None:
    """Build ``Intrinsics`` from configs/camera.yaml if fx/fy/cx/cy are filled in,
    else None (calibration not yet done)."""
    cfg = load_yaml(path or (repo_root() / "configs" / "camera.yaml"))
    k = cfg.get("intrinsics") or {}
    if not all(k.get(x) is not None for x in ("fx", "fy", "cx", "cy")):
        return None
    return Intrinsics(fx=float(k["fx"]), fy=float(k["fy"]),
                      cx=float(k["cx"]), cy=float(k["cy"]),
                      width=int(cfg.get("width", 1280)),
                      height=int(cfg.get("height", 720)))


def calibrate_intrinsics(images: list[np.ndarray], cols: int = 9, rows: int = 6,
                         square_mm: float = 25.0, min_views: int = 3):
    """Recover camera intrinsics from checkerboard views.

    Returns ``(Intrinsics, reproj_error)`` or ``(None, None)`` if fewer than
    ``min_views`` boards were detected. ``cols``/``rows`` are *inner-corner* counts.
    """
    import cv2

    if not images:
        return None, None
    h, w = images[0].shape[:2]
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_mm * 1e-3)
    obj_points, img_points = [], []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)
        if found:
            obj_points.append(objp)
            img_points.append(corners)
    if len(obj_points) < min_views:
        return None, None
    err, mtx, _dist, _rv, _tv = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None)
    intr = Intrinsics(fx=float(mtx[0, 0]), fy=float(mtx[1, 1]),
                      cx=float(mtx[0, 2]), cy=float(mtx[1, 2]),
                      width=w, height=h)
    return intr, float(err)
