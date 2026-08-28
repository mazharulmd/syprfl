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

Stateful: accumulates each client's update history across rounds.

NOTE: requires PLAINTEXT per-client updates - incompatible with secure
aggregation. This is the gap SyPrFL fills.
"""
from __future__ import annotations

import numpy as np
import torch

from syprfl.defenses._flatten import stack_deltas, vector_to_delta


class FoolsGold:
    def __init__(self, n_clients: int, epsilon: float = 1e-5, confidence: float = 1.0,
                 flag_threshold: float = 0.5):
        self.n_clients = n_clients
        self.epsilon = epsilon
        self.confidence = confidence
        # Reporting only: FoolsGold has no explicit accept/reject step, it just
        # scales by wv. To score it with the same detection precision/recall as
        # SyPrFL we call a client "flagged" when its sharpened wv drops below
        # this threshold. Not part of the original algorithm and it does not
        # affect aggregation.
        self.flag_threshold = flag_threshold
        self.last_flagged = set()
        self.history = None

    def aggregate(self, client_deltas, client_weights):
        n = len(client_deltas)
        M = stack_deltas(client_deltas)
        d = M.shape[1]

        if self.history is None:
            self.history = torch.zeros(n, d)
        self.history += M
        H = self.history

        # cosine similarity matrix of histories
        norms = H.norm(dim=1, keepdim=True) + self.epsilon
        Hn = H / norms
        cs = (Hn @ Hn.t()).numpy()
        np.fill_diagonal(cs, 0.0)

        maxcs = cs.max(axis=1) + self.epsilon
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
        if wv.max() > self.epsilon:
            wv = wv / wv.max()
        # avoid exact 0/1 before logit
        wv = np.clip(wv, self.epsilon, 1.0 - self.epsilon)
        # logit sharpening
        wv = self.confidence * (np.log(wv / (1.0 - wv)) + 0.5)
        wv = np.clip(wv, 0.0, 1.0)

        # record suppressed clients before the sum-normalisation rescales wv
        self.last_flagged = {i for i in range(n) if wv[i] < self.flag_threshold}

        s = wv.sum()
        if s <= self.epsilon:
            wv = np.ones(n)
            s = float(n)
        wv = torch.from_numpy((wv / s).astype("float32"))

        agg = (M * wv.view(-1, 1)).sum(dim=0)
        return vector_to_delta(agg, client_deltas[0])
