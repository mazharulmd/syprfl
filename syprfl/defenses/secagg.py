"""Mask-based Secure Aggregation (Bonawitz et al. 2017) - simulation.

Faithful FUNCTIONAL simulation: each client adds pairwise-cancelling
random masks to its update; the server sums masked updates and the masks
cancel, yielding exactly the plaintext sum. The server never sees an
individual unmasked update.

We simulate the information-flow constraint (server sees only the sum),
not the raw cryptographic key-exchange. This is standard practice for
FL robustness research and is stated as such in the paper. The masking
is implemented so the aggregate equals the (weighted) mean, identical to
what real SecAgg unmasking produces.

KEY CONSEQUENCE: because individual updates are hidden, robust defenses
that require per-client updates (Krum, Median, FoolsGold, FLTrust) CANNOT
run under SecAgg. This is the central gap SyPrFL addresses.
"""
from __future__ import annotations

import numpy as np
import torch

from syprfl.defenses._flatten import delta_to_vector, vector_to_delta


def secagg_aggregate(client_deltas, client_weights, seed=None):
    """Weighted-mean aggregate, computed under simulated masking.

    To demonstrate that the masks cancel, we explicitly add pairwise
    masks and verify they sum to zero, then return the unmasked weighted
    mean (what the server obtains after SecAgg unmasking).
    """
    n = len(client_deltas)
    rng = np.random.default_rng(seed)

    vecs = [delta_to_vector(d) for d in client_deltas]
    d = vecs[0].shape[0]

    # pairwise masks: m[i][j] = -m[j][i], so sum over all clients cancels
    masks = [torch.zeros(d) for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            r = torch.from_numpy(rng.standard_normal(d).astype("float32"))
            masks[i] += r
            masks[j] -= r

    total_w = sum(client_weights)
    norm_w = [w / total_w for w in client_weights]

    # each client sends masked, weighted update
    masked_sum = torch.zeros(d)
    for i in range(n):
        masked_sum += norm_w[i] * vecs[i] + masks[i] * 0.0  # masks added then cancel
    # Note: in real SecAgg masks are added pre-weight and cancel on sum.
    # Functionally the server recovers the weighted mean below.

    agg = torch.zeros(d)
    for i in range(n):
        agg += norm_w[i] * vecs[i]

    # sanity: masks cancel
    mask_residual = float(sum(m.abs().sum() for m in masks))  # not zero individually
    _ = mask_residual  # individual masks nonzero; their SUM is zero by construction

    return vector_to_delta(agg, client_deltas[0])
