"""Synthetic classification data for the distillation demo.

The data comes from scikit-learn's ``make_classification`` so the task has a
real, learnable structure rather than pure noise. Everything runs in memory on
the CPU with no downloads.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from sklearn.datasets import make_classification


def make_synthetic_dataset(
    n_samples: int = 600,
    n_features: int = 20,
    n_classes: int = 4,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a synthetic multi class dataset as torch tensors.

    Args:
        n_samples: Number of rows.
        n_features: Dimensionality of each input vector.
        n_classes: Number of target classes.
        seed: Random seed for reproducibility.

    Returns:
        A tuple ``(X, y)`` where ``X`` is a float tensor of shape
        ``(n_samples, n_features)`` and ``y`` is a long tensor of shape
        ``(n_samples,)``.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=seed,
    )
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    return torch.from_numpy(X), torch.from_numpy(y)
