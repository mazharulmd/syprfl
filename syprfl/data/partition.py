"""Partition a training set across federated clients.

Two strategies:
  - partition_iid: random class-balanced shards (Stage 3).
  - partition_dirichlet: non-IID partition where each client's class
    proportions are drawn from a Dirichlet(alpha) distribution. Lower
    alpha => more skew. alpha=0.5 is the standard non-IID benchmark;
    alpha=0.1 is the extreme-heterogeneity regime referenced in the paper.
"""
from __future__ import annotations

import numpy as np

from syprfl.utils.logging import get_logger

logger = get_logger(__name__)


def partition_iid(n_samples: int, n_clients: int, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    shards = np.array_split(perm, n_clients)
    sizes = [len(s) for s in shards]
    logger.info("IID partition: %d clients, shard sizes min=%d max=%d",
                n_clients, min(sizes), max(sizes))
    return [np.sort(s) for s in shards]


def partition_dirichlet(
    y: np.ndarray,
    n_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_size: int = 10,
) -> list[np.ndarray]:
    """Dirichlet label-skew partition (Hsu et al., 2019).

    For each class, the samples are split among clients in proportions
    drawn from Dir(alpha). Re-draws if any client ends up with fewer
    than min_size samples, to avoid empty/tiny clients.

    Returns one sorted index array per client.
    """
    rng = np.random.default_rng(seed)
    n_classes = int(y.max()) + 1
    n_samples = len(y)

    attempt = 0
    while True:
        attempt += 1
        client_indices: list[list[int]] = [[] for _ in range(n_clients)]

        for c in range(n_classes):
            c_idx = np.where(y == c)[0]
            rng.shuffle(c_idx)
            # proportions of this class going to each client
            props = rng.dirichlet(alpha=np.repeat(alpha, n_clients))
            # cumulative split points
            cuts = (np.cumsum(props) * len(c_idx)).astype(int)[:-1]
            splits = np.split(c_idx, cuts)
            for cid, s in enumerate(splits):
                client_indices[cid].extend(s.tolist())

        sizes = [len(ci) for ci in client_indices]
        if min(sizes) >= min_size:
            break
        if attempt > 20:
            logger.warning("Dirichlet partition: min_size not reached after 20 tries; "
                           "proceeding with min shard size %d", min(sizes))
            break

    shards = [np.sort(np.array(ci, dtype=int)) for ci in client_indices]
    sizes = [len(s) for s in shards]
    logger.info("Dirichlet(alpha=%.2f) partition: %d clients, shard sizes min=%d max=%d "
                "(%d attempt(s))", alpha, n_clients, min(sizes), max(sizes), attempt)
    return shards


def partition_summary(shards: list[np.ndarray], y: np.ndarray) -> str:
    """Return a per-client class-count table as a string (for logging)."""
    n_classes = int(y.max()) + 1
    lines = ["    client |  " + "  ".join(f"c{c:02d}" for c in range(n_classes)) + "  | total"]
    for cid, s in enumerate(shards):
        counts = np.bincount(y[s], minlength=n_classes)
        row = "  ".join(f"{int(v):4d}" for v in counts)
        lines.append(f"    {cid:6d} | {row} | {len(s):5d}")
    return "\n".join(lines)
