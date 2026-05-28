"""SyPrFL aggregator: DP-PCC detection + trust-weighted aggregation.

Combines:
  - projection channel + DP-PCC (syprfl.defenses.dppcc) to assign trust
    weights w_i (1 for honest, 1/|g| for flagged Sybil-cluster members);
  - weighted aggregation of the (masked) full updates by those weights.

The weighted-SecAgg construction of the paper computes, after unmasking,
the trust-weighted mean of client updates. This implements that functional
result. Stateful (DP-PCC carries the adaptive tau baseline across rounds).
"""
from __future__ import annotations

import torch

from syprfl.defenses.dppcc import DPPCC
from syprfl.defenses._flatten import delta_to_vector, vector_to_delta
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)


class SyPrFL:
    def __init__(self, k=64, clip_C=50.0, noise_sigma=0.5, gamma=1.5,
                 alpha=0.8, min_cluster_size=2, seed=42, verbose=False):
        self.dppcc = DPPCC(k=k, clip_C=clip_C, noise_sigma=noise_sigma,
                           gamma=gamma, alpha=alpha,
                           min_cluster_size=min_cluster_size, seed=seed)
        self.verbose = verbose
        self.last_flagged = set()

    def aggregate(self, client_deltas, client_weights):
        n = len(client_deltas)
        trust, flagged, info = self.dppcc.detect(client_deltas)
        self.last_flagged = flagged
        if self.verbose:
            logger.info("DP-PCC flagged %s (tau=%.3f)",
                        sorted(flagged), info["tau"] or -1)

        # combine trust weights with data-size weights
        combined = [trust[i] * client_weights[i] for i in range(n)]
        total = sum(combined)
        if total <= 1e-12:
            combined = list(client_weights)
            total = sum(combined)
        nw = [c / total for c in combined]

        vecs = [delta_to_vector(d) for d in client_deltas]
        agg = torch.zeros_like(vecs[0])
        for i in range(n):
            agg += nw[i] * vecs[i]
        return vector_to_delta(agg, client_deltas[0])
