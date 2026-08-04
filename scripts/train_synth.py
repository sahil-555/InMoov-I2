"""Train the PointNet-style grasp-synthesis net on point clouds sampled from shape
primitives, labelled by the analytic grasp criterion (proposal Phase-4 upgrade).

Self-contained: it samples surface point clouds for box/sphere/cylinder objects
placed across the workspace, labels each with analytic feasibility + the analytic
target closure, and trains GraspSynthNet to jointly classify feasibility and regress
closure/wrist.

    python scripts/train_synth.py --n 2000 --epochs 40
    python scripts/train_synth.py --smoke
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inmoov_grasp.grasp.analytic import synthesize_grasp  # noqa: E402
from inmoov_grasp.grasp.synth_net import GraspSynthNet  # noqa: E402


def sample_pointcloud(shape: str, half: float, n: int, rng) -> np.ndarray:
    """N surface points (centred at origin) for a primitive of given half-size."""
    if shape == "sphere":
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        pts = v * half
    elif shape == "cylinder":
        th = rng.uniform(0, 2 * np.pi, n)
        z = rng.uniform(-half, half, n)
        pts = np.column_stack([half * np.cos(th), half * np.sin(th), z])
    else:  # box: points on faces
        pts = rng.uniform(-half, half, (n, 3))
        face = rng.integers(0, 3, n)
        sign = rng.choice([-1.0, 1.0], n)
        pts[np.arange(n), face] = sign * half
    return pts.astype("float32") + rng.normal(0, half * 0.02, (n, 3)).astype("float32")


def make_batch(bs: int, n_pts: int, rng):
    shapes = ("box", "sphere", "cylinder")
    clouds, feas, clos = [], [], []
    for _ in range(bs):
        shape = shapes[int(rng.integers(3))]
        half = float(rng.uniform(0.002, 0.024))
        pos = (float(rng.uniform(-0.035, 0.035)),
               float(rng.uniform(0.025, 0.085)),
               float(rng.uniform(-0.035, 0.035)))
        g = synthesize_grasp(shape, (half, half, half), pos)
        clouds.append(sample_pointcloud(shape, half, n_pts, rng))
        feas.append(1.0 if g.feasible else 0.0)
        clos.append(g.closure)
    return (np.stack(clouds), np.array(feas, "float32"), np.array(clos, "float32"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--pts", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    net = GraspSynthNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), a.lr)
    bce, mse = nn.BCEWithLogitsLoss(), nn.MSELoss()

    n_batches = 1 if a.smoke else max(1, a.n // a.bs)
    epochs = 1 if a.smoke else a.epochs
    # fixed validation batch
    vc, vf, vk = make_batch(64, a.pts, np.random.default_rng(999))
    vc = torch.tensor(vc).to(dev); vf = torch.tensor(vf).to(dev)
    best = 0.0
    for ep in range(epochs):
        net.train()
        last = 0.0
        for _ in range(n_batches):
            c, f, k = make_batch(a.bs, a.pts, rng)
            c = torch.tensor(c).to(dev); f = torch.tensor(f).to(dev); k = torch.tensor(k).to(dev)
            out = net(c)
            loss = bce(out[:, 0], f) + mse(out[:, 1], k)
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss.item())
        net.eval()
        with torch.no_grad():
            pf = (torch.sigmoid(net(vc)[:, 0]) > 0.5).float()
            acc = (pf == vf).float().mean().item()
        best = max(best, acc)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"epoch {ep+1}/{epochs} loss={last:.3f} val_feas_acc={acc:.2f}")

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"state": net.state_dict(), "pts": a.pts}, "checkpoints/grasp_synth.pt")
    print(f"device={dev} best_val_feas_acc={best:.2f}")
    print("TRAIN_SYNTH_OK")


if __name__ == "__main__":
    main()
