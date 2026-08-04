import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import trimesh

from asset_prep import cluster_components, convex_hull_obj, fingertip_hull

TIPS = ROOT / "3d textures" / "InMoov Right i2" / "i2_FingersTipX5V2.stl"


def test_cluster_to_five():
    m = trimesh.load(TIPS, force="mesh")
    groups = cluster_components(m, k=5)
    assert len(groups) == 5
    # groups are ordered left->right by X centroid
    xs = [float(g.centroid[0]) for g in groups]
    assert xs == sorted(xs)


def test_hull_is_convex():
    m = trimesh.load(TIPS, force="mesh")
    hull = convex_hull_obj(cluster_components(m, 5)[0])
    assert hull.is_convex


def test_fingertip_hull_metric_and_convex():
    # Procedural fingertip collider: real per-tip STLs don't exist (combined
    # print-bed file won't split cleanly), so colliders are sized convex hulls.
    h = fingertip_hull()
    assert h.is_convex
    ext = h.bounds[1] - h.bounds[0]
    assert all(e < 0.025 for e in ext)          # fingertip-sized, in METRES
    assert all(abs(c) < 1e-3 for c in h.centroid)  # centred on origin
