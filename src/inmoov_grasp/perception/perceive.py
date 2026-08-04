"""Perceivers — turn a frame into a ``PerceptionResult`` the rest of the loop trusts.

``SimPerceiver`` is the source-of-truth path used by the closed loop and eval: it
renders the fixed workspace camera in MuJoCo and reads instance masks + metric depth
straight from the sim, producing detections with the exact 7-d features the trained
MLP expects. ``RealPerceiver`` is the identical-output hardware path (camera ->
Depth-Anything -> YOLO/open-vocab -> SAM2); it is weight/key-gated and constructed
the same way so sim-to-real is a backend swap, not a rewrite.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..sim.render_rgbd import render
from .detect_yolo import detections_from_seg
from .types import Intrinsics, PerceptionResult


def object_geom_ids(model, body_prefix: str = "object") -> list[int]:
    """Geom ids belonging to bodies whose name starts with ``body_prefix`` — the
    free-floating graspable objects injected by ``sim.scene``."""
    ids = []
    for g in range(model.ngeom):
        bid = int(model.geom_bodyid[g])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if name and name.startswith(body_prefix):
            ids.append(g)
    return ids


class SimPerceiver:
    """Perception over a MuJoCo scene (the offline, ground-truth-backed path)."""

    def __init__(self, model, camera: str = "grasp_cam", width: int = 160,
                 height: int = 120, body_prefix: str = "object",
                 depth_noise: float = 0.0):
        self.model = model
        self.camera = camera
        self.width = width
        self.height = height
        self.depth_noise = depth_noise         # std (m) of additive depth sensor noise
        self.intrinsics = Intrinsics.from_mujoco(model, camera, width, height)
        self._obj_ids = object_geom_ids(model, body_prefix)

    def _objects_in_frustum(self, data) -> bool:
        """Ground truth: is any real object geom actually inside the camera frustum?
        The offscreen GL render can be corrupted by other libraries in-process (e.g.
        torch) and fabricate a phantom blob; this sim-path check rejects detections
        when no real object is in view, so a bad render can't invent a graspable."""
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera)
        if cid < 0 or not self._obj_ids:
            return True  # free camera / no objects: don't second-guess the render
        cam_pos = np.asarray(data.cam_xpos[cid], float)
        cam_mat = np.asarray(data.cam_xmat[cid], float).reshape(3, 3)
        x_ax, y_ax, z_ax = cam_mat[:, 0], cam_mat[:, 1], cam_mat[:, 2]
        fovy = float(self.model.cam_fovy[cid])
        ty = np.tan(np.radians(fovy) / 2.0)
        tx = ty * (self.width / self.height)
        for g in self._obj_ids:
            vec = np.asarray(data.geom_xpos[g], float) - cam_pos
            depth = -float(vec @ z_ax)            # MuJoCo camera looks along -z
            if depth <= 1e-4:
                continue
            if abs(vec @ x_ax) <= tx * depth and abs(vec @ y_ax) <= ty * depth:
                return True
        return False

    def perceive(self, data) -> PerceptionResult:
        img = render(self.model, data, w=self.width, h=self.height, camera=self.camera)
        depth = img["depth"].astype("float32")
        if self.depth_noise > 0:
            rng = np.random.default_rng(0)
            depth = depth + rng.normal(0.0, self.depth_noise, depth.shape).astype("float32")
            depth = np.clip(depth, 0.0, None)
        if self._objects_in_frustum(data):
            id_to_label = {}
            for gid in self._obj_ids:
                bid = int(self.model.geom_bodyid[gid])
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
                if bname:
                    id_to_label[gid] = bname
            dets = detections_from_seg(img["seg"], depth, self._obj_ids,
                                       intrinsics=self.intrinsics,
                                       id_to_label=id_to_label)
        else:
            dets = []  # no real object in view -> ignore any phantom render blobs
        return PerceptionResult(rgb=img["rgb"], depth=depth,
                                detections=dets, intrinsics=self.intrinsics)


class RealPerceiver:
    """Hardware perception path (camera + learned models). Weight/key-gated: each
    backend raises an informative error until its checkpoint exists, so this never
    silently fabricates results. Output type is identical to ``SimPerceiver``."""

    def __init__(self, camera, depth_estimator, detector, intrinsics: Intrinsics,
                 segmenter=None, table_distance_m: float | None = None):
        self.camera = camera
        self.depth = depth_estimator
        self.detector = detector
        self.segmenter = segmenter
        self.intrinsics = intrinsics
        self.table_distance_m = table_distance_m

    def perceive(self, frame: np.ndarray | None = None) -> PerceptionResult:
        from .features import bbox_from_mask, extract_features
        from .roi import object_points

        rgb = frame if frame is not None else self.camera.read()
        rel = self.depth.predict(rgb)
        if self.table_distance_m is not None:
            from ..sensing.depth import to_metric_from_plane
            plane = np.ones(rel.shape, dtype=bool)
            depth = to_metric_from_plane(rel, plane, self.table_distance_m)
        else:
            depth = rel.astype("float32")
        dets = self.detector.detect(rgb)
        if self.segmenter is not None and dets:
            masks = self.segmenter.segment(rgb, [d.bbox for d in dets])
            for d, m in zip(dets, masks):
                d.mask = m
                d.features, _ = extract_features(m, depth)
                d.points = object_points(depth, m, self.intrinsics)
                d.bbox = bbox_from_mask(m)
        return PerceptionResult(rgb=rgb, depth=depth, detections=dets,
                                intrinsics=self.intrinsics)
