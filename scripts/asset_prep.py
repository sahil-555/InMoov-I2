"""Turn the raw i2 STL into MuJoCo-ready OBJ meshes (in METRES).

What this produces in `assets/hand/meshes/`:
  palm_visual.obj    - full palm STL (visual geom)
  palm_collider.obj  - convex hull of the palm (contact geom)
  fingertip_0..4.obj - 5 procedural fingertip convex hulls (contact geoms)

Why procedural fingertips: the shipped `i2_FingersTipX5V2.stl` is a *print-bed*
layout of ~10 loose components (5 tips + insert caps, staggered in 2 rows). No
geometric rule recovers the 5 anatomical tips reliably, and no per-finger STLs
exist. The design calls for convex-hull tip colliders anyway, so each fingertip
collider is a correctly-sized convex hull, re-centred on the origin, that Task 5
places on the finger's distal link. When individual tip STLs are exported from
CAD, drop them in and swap the procedural hulls — `cluster_components` /
`convex_hull_obj` are kept and tested for that path.

    python scripts/asset_prep.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "3d textures" / "InMoov Right i2"
OUT = ROOT / "assets" / "hand" / "meshes"
REPORTS = ROOT / "reports" / "assets"

MM2M = 0.001  # raw STL is in millimetres; the MuJoCo model is in metres


def cluster_components(mesh, k: int = 5):
    """Group a mesh's connected components into k clusters by ascending X centroid.

    Equal-count contiguous chunks of the X-sorted components, so exactly k
    non-empty groups always come back (when there are >= k components), ordered
    left->right. Returns the components themselves when there are <= k.
    """
    comps = mesh.split(only_watertight=False)
    comps = sorted(comps, key=lambda c: float(c.centroid[0]))
    if len(comps) <= k:
        return comps
    groups = []
    for idx in np.array_split(np.arange(len(comps)), k):
        groups.append(trimesh.util.concatenate([comps[i] for i in idx]))
    return sorted(groups, key=lambda g: float(g.centroid[0]))


def convex_hull_obj(mesh):
    """Convex hull of a mesh (never feed raw non-convex geometry to a collider)."""
    return mesh.convex_hull


def fingertip_hull(length_m: float = 0.018, width_m: float = 0.012,
                   height_m: float = 0.012):
    """A fingertip-sized convex hull (metres), elongated along finger-forward (+Y),
    re-centred on the origin. This is the contact site that later carries the
    silicone pad + magnet model."""
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    sphere.apply_scale((width_m / 2.0, length_m / 2.0, height_m / 2.0))
    hull = sphere.convex_hull
    hull.apply_translation(-hull.centroid)
    return hull


def _render_check(palm, tips) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    REPORTS.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8, 4))
    for n, (title, mesh) in enumerate(
        [("palm_collider (hull)", palm)] + [(f"fingertip_{i}", t) for i, t in enumerate(tips)]
    ):
        ax = fig.add_subplot(2, 3, n + 1, projection="3d")
        tri = mesh.vertices[mesh.faces]
        ax.add_collection3d(Poly3DCollection(tri, alpha=1.0, facecolor="#7fa8d6", edgecolor="none"))
        b0, b1 = mesh.bounds
        c = (b0 + b1) / 2
        r = float((b1 - b0).max()) / 2 or 0.01
        ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_zlim(c[2]-r, c[2]+r)
        ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.set_title(title, fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "cluster_check.png", dpi=110); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # Use the solid hand BODY (HandPDI6225V2) for the visual, not the thin
    # PalmPDI6225V3 back-plate (servo-mount cutouts make it look like half a palm).
    palm = trimesh.load(RAW / "i2_HandPDI6225V2.stl", force="mesh")
    palm.apply_scale(MM2M)  # mm -> m
    palm.export(OUT / "palm_visual.obj")
    palm_hull = convex_hull_obj(palm)
    palm_hull.export(OUT / "palm_collider.obj")

    tips = [fingertip_hull() for _ in range(5)]
    for i, t in enumerate(tips):
        t.export(OUT / f"fingertip_{i}.obj")

    _render_check(palm_hull, tips)
    print(f"wrote meshes -> {OUT}")
    print(f"render gate   -> {REPORTS / 'cluster_check.png'}")
    print("ASSET_PREP_OK")


if __name__ == "__main__":
    main()
