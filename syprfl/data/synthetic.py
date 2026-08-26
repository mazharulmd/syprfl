"""Synthetic IoT-IDS-shaped dataset, for tests and offline smoke runs.

The three real datasets are large downloads, which makes it impossible to
run the pipeline in CI or on a machine that has not fetched them. This
backend produces a tabular multi-class problem with the same shape and
the same awkward properties as the real ones -- many features, an
imbalanced benign-plus-attack-categories label distribution, clusters of
correlated features -- so that every code path (partitioning, attacks,
defenses, detection metrics, tables) can be exercised end to end without
any data on disk.

It is a test fixture, not an evaluation dataset: nothing reported in the
paper should come from it.
"""
from __future__ import annotations

import numpy as np


def make_synthetic(n_samples: int = 4000, n_features: int = 32,
                   n_classes: int = 6, seed: int = 42,
                   imbalance: float = 2.0):
    """Return ``(X, y)`` with class-correlated Gaussian clusters.

    ``imbalance`` shapes the class prior: 1.0 is uniform, larger values
    concentrate mass on the first ("benign") class, as in the real
    IoT-IDS captures.
    """
    rng = np.random.default_rng(seed)

    prior = np.array([imbalance ** (-i / max(1, n_classes - 1))
                      for i in range(n_classes)])
    prior = prior / prior.sum()
    y = rng.choice(n_classes, size=n_samples, p=prior)

    # each class gets a centre in a random low-dimensional subspace, so
    # features are correlated rather than independent
    rank = max(2, n_features // 4)
    basis = rng.normal(0, 1, size=(rank, n_features))
    centres = rng.normal(0, 1.5, size=(n_classes, rank)) @ basis

    X = centres[y] + rng.normal(0, 1.0, size=(n_samples, n_features))
    # a few heavy-tailed count-like features, as in flow statistics
    heavy = min(4, n_features)
    X[:, :heavy] += rng.exponential(1.0, size=(n_samples, heavy))
    return X.astype(np.float32), y.astype(np.int64)
