"""PointNet-style grasp-synthesis network (the proposal's Phase-4 learned upgrade).

A compact, permutation-invariant point-cloud encoder (shared per-point MLP + global
max-pool, the PointNet core that PointNet++ builds on) with a head that predicts a
grasp from the object's partial cloud: a feasibility logit plus regressed closure and
wrist. Kept small for the 6 GB GTX 1060. Trained by ``scripts/train_synth.py`` on
point clouds sampled from shape primitives with the analytic label.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PointNetEncoder(nn.Module):
    """(B, N, 3) point cloud -> (B, feat_dim) permutation-invariant global feature."""

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, feat_dim, 1), nn.BatchNorm1d(feat_dim), nn.ReLU(),
        )

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        x = pts.transpose(1, 2)            # (B,3,N)
        x = self.mlp(x)                    # (B,feat,N)
        return torch.max(x, dim=2).values  # (B,feat) global max-pool


class GraspSynthNet(nn.Module):
    """Predict (feasibility_logit, closure, wrist) from a point cloud."""

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.encoder = PointNetEncoder(feat_dim)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 3),
        )

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        """Returns (B,3): column 0 = feasibility logit, 1 = closure, 2 = wrist."""
        return self.head(self.encoder(pts))

    @staticmethod
    def split(out: torch.Tensor):
        """(feasibility_prob, closure, wrist) from a raw forward output."""
        return torch.sigmoid(out[:, 0]), out[:, 1], out[:, 2]
