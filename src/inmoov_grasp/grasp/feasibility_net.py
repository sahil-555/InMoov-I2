"""v1 grasp-feasibility models.

GraspFeasibilityMLP (default): consumes perception features extracted from the object's
mask + depth (apparent area, centroid, bbox, mean depth) -- what the real stack (SAM2
mask + Depth-Anything) yields -- and predicts graspability. Learnable + honest (features
come from the image, not ground-truth size/pose).

GraspFeasibilityNet: a small RGB-D CNN kept for the image-based upgrade with more
data/resolution; the proposal's PointNet++ grasp-pose regressor is the full Phase-4.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GraspFeasibilityMLP(nn.Module):
    def __init__(self, in_dim: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class GraspFeasibilityNet(nn.Module):
    def __init__(self, in_ch: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
