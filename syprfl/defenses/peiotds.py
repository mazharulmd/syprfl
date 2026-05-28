"""PEIoT-DS (Husnoo et al.) closest baseline: FedAvg + momentum + client-level DP.

Each client clips its own update and adds Gaussian noise locally (client-level
DP), then server applies momentum aggregation. No Sybil defense.
Stateful: maintains server-side momentum buffer.
"""
from __future__ import annotations

import numpy as np
import torch

from syprfl.defenses._flatten import delta_to_vector, vector_to_delta


class PEIoTDS:
    def __init__(self, clip_C=15.0, noise_sigma=0.001, momentum=0.9, seed=None):
        self.clip_C = clip_C
        self.noise_sigma = noise_sigma
        self.momentum = momentum
        self.rng = np.random.default_rng(seed)
        self.velocity = None

    def _clip(self, v):
        nrm = v.norm()
        return v * (self.clip_C / (nrm + 1e-12)) if nrm > self.clip_C else v

    def aggregate(self, client_deltas, client_weights):
        n = len(client_deltas)
        total_w = sum(client_weights)
        nw = [w / total_w for w in client_weights]

        agg = None
        for i, d in enumerate(client_deltas):
            v = self._clip(delta_to_vector(d))
            noise = torch.from_numpy(
                self.rng.normal(0, self.noise_sigma * self.clip_C,
                                size=tuple(v.shape)).astype("float32"))
            v = v + noise
            agg = nw[i] * v if agg is None else agg + nw[i] * v

        if self.velocity is None:
            self.velocity = torch.zeros_like(agg)
        self.velocity = self.momentum * self.velocity + agg
        return vector_to_delta(self.velocity, client_deltas[0])
