"""Small teacher and student multilayer perceptrons for the demo.

The teacher is intentionally wider and deeper than the student. After the
teacher is trained on the synthetic task it acts as a fixed source of soft
targets, and the smaller student learns to mimic it.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TeacherNet(nn.Module):
    """A wider two hidden layer MLP used as the teacher."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StudentNet(nn.Module):
    """A narrow single hidden layer MLP used as the student."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden: int = 16,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
