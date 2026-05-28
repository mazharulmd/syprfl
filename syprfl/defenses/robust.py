"""Robust aggregation baselines: Krum, Multi-Krum, Median, Trimmed Mean.

Each exposes an aggregate(client_deltas, client_weights) -> delta dict
signature compatible with syprfl.fl.server.Server.
"""
from __future__ import annotations

import torch

from syprfl.defenses._flatten import stack_deltas, vector_to_delta


def _pairwise_sq_dists(M):
    """M: (n x d) -> (n x n) squared euclidean distances."""
    sq = (M * M).sum(dim=1, keepdim=True)
    d2 = sq + sq.t() - 2.0 * (M @ M.t())
    return torch.clamp(d2, min=0.0)


def krum_aggregate(client_deltas, client_weights, n_malicious=None):
    """Krum (Blanchard et al. 2017): pick the single client whose update
    is closest to its n-f-2 nearest neighbours, return that update.
    """
    n = len(client_deltas)
    f = n_malicious if n_malicious is not None else max(1, n // 4)
    M = stack_deltas(client_deltas)
    d2 = _pairwise_sq_dists(M)

    k = max(1, n - f - 2)   # neighbours to sum
    scores = []
    for i in range(n):
        dists = d2[i].clone()
        dists[i] = float("inf")           # exclude self
        nearest = torch.topk(dists, k, largest=False).values
        scores.append(nearest.sum().item())
    best = int(torch.tensor(scores).argmin())
    return vector_to_delta(M[best], client_deltas[best])


def multi_krum_aggregate(client_deltas, client_weights, n_malicious=None, m=None):
    """Multi-Krum: average the m updates with the lowest Krum scores."""
    n = len(client_deltas)
    f = n_malicious if n_malicious is not None else max(1, n // 4)
    if m is None:
        m = max(1, n - f)
    M = stack_deltas(client_deltas)
    d2 = _pairwise_sq_dists(M)

    k = max(1, n - f - 2)
    scores = []
    for i in range(n):
        dists = d2[i].clone()
        dists[i] = float("inf")
        nearest = torch.topk(dists, k, largest=False).values
        scores.append(nearest.sum().item())
    order = torch.tensor(scores).argsort()[:m]
    selected = M[order].mean(dim=0)
    return vector_to_delta(selected, client_deltas[0])


def median_aggregate(client_deltas, client_weights):
    """Coordinate-wise median (Yin et al. 2018)."""
    M = stack_deltas(client_deltas)
    med = M.median(dim=0).values
    return vector_to_delta(med, client_deltas[0])


def trimmed_mean_aggregate(client_deltas, client_weights, beta=0.2):
    """Coordinate-wise trimmed mean: drop top/bottom beta fraction, average rest."""
    n = len(client_deltas)
    M = stack_deltas(client_deltas)
    k = int(beta * n)
    sorted_M, _ = torch.sort(M, dim=0)
    if k > 0:
        trimmed = sorted_M[k:n - k]
    else:
        trimmed = sorted_M
    mean = trimmed.mean(dim=0)
    return vector_to_delta(mean, client_deltas[0])
