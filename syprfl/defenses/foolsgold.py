"""FoolsGold (Fung et al. 2020) - the key Sybil-aware baseline.

Down-weights clients whose cumulative update histories are mutually too
similar (the Sybil signature). Honest non-IID clients point in diverse
directions; Sybil clones agree, so they get suppressed.

This is the canonical formulation used in FL robustness benchmarks:
  1. cs[i,j] = cosine(history_i, history_j), diagonal zeroed
  2. pardoning: if maxcs_i < maxcs_j, scale cs[i,j] by maxcs_i/maxcs_j
  3. wv_i = 1 - max_j cs[i,j]      (more similar -> lower weight)
  4. normalize so max(wv)=1
  5. logit sharpening: wv = a * (ln(wv/(1-wv)) + 0.5), clipped to [0,1]
     (a = confidence; clamp wv away from 0/1 first to avoid +-inf)
  6. weighted average of CURRENT updates by wv

The weighting step is factored out into :func:`foolsgold_weights` so the
FoolsGold+DP baseline (:mod:`syprfl.defenses.foolsgold_dp`) can reuse it
verbatim on either plaintext histories or DP projections.

Stateful: accumulates each client's update history across rounds.

NOTE: requires PLAINTEXT per-client updates - incompatible with secure
aggregation. This is the gap SyPrFL fills.
"""
from __future__ import annotations

import numpy as np
import torch

from syprfl.defenses._flatten import stack_deltas, vector_to_delta

FLAG_THRESHOLD = 0.5      # weight below this counts as "flagged", for metrics


def foolsgold_weights(H, epsilon: float = 1e-5, confidence: float = 1.0):
    """FoolsGold weight vector from a matrix of per-client histories.

    ``H`` is ``(n x m)``: cumulative updates in any space (full parameter
    space for plain FoolsGold, projection space for the DP variant).
    Returns unnormalized weights in ``[0, 1]``.
    """
    H = torch.as_tensor(H, dtype=torch.float32)
    n = H.shape[0]
    norms = H.norm(dim=1, keepdim=True) + epsilon
    Hn = H / norms
    cs = (Hn @ Hn.t()).numpy().astype(np.float64)
    np.fill_diagonal(cs, 0.0)

    maxcs = cs.max(axis=1) + epsilon
    # pardoning
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if maxcs[i] < maxcs[j]:
                cs[i, j] *= maxcs[i] / maxcs[j]

    wv = 1.0 - cs.max(axis=1)          # (n,)
    wv = np.clip(wv, 0.0, 1.0)
    # normalize so the most-trusted client has weight 1
    if wv.max() > epsilon:
        wv = wv / wv.max()
    # avoid exact 0/1 before logit
    wv = np.clip(wv, epsilon, 1.0 - epsilon)
    # logit sharpening
    wv = confidence * (np.log(wv / (1.0 - wv)) + 0.5)
    return np.clip(wv, 0.0, 1.0)


class FoolsGold:
    def __init__(self, n_clients: int, epsilon: float = 1e-5, confidence: float = 1.0):
        self.n_clients = n_clients
        self.epsilon = epsilon
        self.confidence = confidence
        self.history = None
        self.last_weights: list[float] = []
        self.last_flagged: set[int] = set()

    def aggregate(self, client_deltas, client_weights):
        n = len(client_deltas)
        M = stack_deltas(client_deltas)
        d = M.shape[1]

        if self.history is None:
            self.history = torch.zeros(n, d)
        self.history += M

        wv = foolsgold_weights(self.history, self.epsilon, self.confidence)
        self.last_weights = [float(x) for x in wv]
        self.last_flagged = {i for i, w in enumerate(wv) if w < FLAG_THRESHOLD}

        s = wv.sum()
        if s <= self.epsilon:
            wv = np.ones(n)
            s = float(n)
        wv = torch.from_numpy((wv / s).astype("float32"))

        agg = (M * wv.view(-1, 1)).sum(dim=0)
        return vector_to_delta(agg, client_deltas[0])
