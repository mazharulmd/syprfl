"""DP-FedAvg (Geyer et al. 2017): FedAvg with Gaussian DP noise."""
from __future__ import annotations

import numpy as np
import torch

from syprfl.defenses._flatten import delta_to_vector, vector_to_delta


def _clip_vec(v, C):
    norm = v.norm()
    if norm > C:
        return v * (C / (norm + 1e-12))
    return v


def dp_fedavg_aggregate(client_deltas, client_weights, clip_C=15.0,
                        noise_sigma=0.001, seed=None):
    n = len(client_deltas)
    rng = np.random.default_rng(seed)

    vecs = [_clip_vec(delta_to_vector(d), clip_C) for d in client_deltas]
    total_w = sum(client_weights)
    norm_w = [w / total_w for w in client_weights]

    agg = torch.zeros_like(vecs[0])
    for i in range(n):
        agg += norm_w[i] * vecs[i]

    noise_std = noise_sigma * clip_C / n
    noise = torch.from_numpy(
        rng.normal(0, noise_std, size=tuple(agg.shape)).astype("float32")
    )
    agg = agg + noise
    return vector_to_delta(agg, client_deltas[0])
