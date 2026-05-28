"""DP-PCC: Differentially-Private Projection Cluster Cohesion (Sec 6).

Core SyPrFL detection primitive:
  1. Project each clipped client delta through public Pi (k x d) + Gaussian noise.
  2. Cluster the noisy projections (HDBSCAN).
  3. Compute each cluster\'s cohesion (mean pairwise distance).
  4. Flag clusters whose cohesion < tau/gamma as Sybil groups.
  5. Assign trust weight 1/|g| to flagged members, else 1.
"""
from __future__ import annotations

import numpy as np
import torch

try:
    import hdbscan
    _HAS_HDBSCAN = True
except Exception:
    _HAS_HDBSCAN = False

from syprfl.defenses._flatten import delta_to_vector
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)


def make_projection(d, k, seed=42):
    """Public projection matrix Pi ~ N(0, 1/k), shape (k, d)."""
    rng = np.random.default_rng(seed)
    Pi = rng.normal(0, 1.0 / np.sqrt(k), size=(k, d)).astype("float32")
    return torch.from_numpy(Pi)


def clip_delta(v, C):
    nrm = v.norm()
    return v * (C / (nrm + 1e-12)) if nrm > C else v


def project_updates(client_deltas, Pi, clip_C, noise_sigma, rng):
    """Return (n x k) matrix of noised projections."""
    k = Pi.shape[0]
    projs = []
    for d in client_deltas:
        v = clip_delta(delta_to_vector(d), clip_C)
        p = Pi @ v                                  # (k,)
        noise = torch.from_numpy(
            rng.normal(0, noise_sigma, size=(k,)).astype("float32"))
        projs.append((p + noise).numpy())
    return np.stack(projs)                           # (n x k)


def cluster_cohesion(points):
    """Mean pairwise euclidean distance within a set of points."""
    if len(points) < 2:
        return float("inf")
    diff = points[:, None, :] - points[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(len(points), k=1)
    return float(d[iu].mean())


class DPPCC:
    def __init__(self, k=64, clip_C=50.0, noise_sigma=0.5, gamma=1.5,
                 alpha=0.8, min_cluster_size=2, seed=42, d=None):
        self.k = k
        self.clip_C = clip_C
        self.noise_sigma = noise_sigma
        self.gamma = gamma
        self.alpha = alpha
        self.min_cluster_size = min_cluster_size
        self.seed = seed
        self.Pi = None
        self.d = d
        self.tau = None          # EMA cohesion baseline
        self.rng = np.random.default_rng(seed)

    def _ensure_pi(self, d):
        if self.Pi is None:
            self.d = d
            self.Pi = make_projection(d, self.k, self.seed)

    def detect(self, client_deltas):
        """Return (trust_weights list, flagged set, info dict)."""
        n = len(client_deltas)
        d = delta_to_vector(client_deltas[0]).shape[0]
        self._ensure_pi(d)

        P = project_updates(client_deltas, self.Pi, self.clip_C,
                            self.noise_sigma, self.rng)

        # cluster
        if _HAS_HDBSCAN and n >= 4:
            cl = hdbscan.HDBSCAN(min_cluster_size=self.min_cluster_size,
                                 metric="euclidean")
            labels = cl.fit_predict(P)
        else:
            labels = np.zeros(n, dtype=int)   # fallback: single cluster

        # per-cluster cohesion
        clusters = {}
        for i, lab in enumerate(labels):
            if lab < 0:        # HDBSCAN noise points = singletons (honest)
                continue
            clusters.setdefault(lab, []).append(i)

        cohesions = {lab: cluster_cohesion(P[idx]) for lab, idx in clusters.items()}

        # First flag using the CURRENT-round reference (max cohesion),
        # then update tau only from NON-flagged clusters so suppressed
        # Sybils cannot drag the baseline down over rounds.
        flagged = set()
        if cohesions:
            ref = float(max(cohesions.values()))
            tau_eff = ref if self.tau is None else max(self.tau, ref * 0.5)
            for lab, idx in clusters.items():
                if len(idx) >= self.min_cluster_size and cohesions[lab] * self.gamma < tau_eff:
                    flagged.update(idx)
            # update tau from clusters that were NOT flagged (honest ones)
            honest_coh = [cohesions[lab] for lab, idx in clusters.items()
                          if not any(i in flagged for i in idx)]
            if honest_coh:
                ref_h = float(max(honest_coh))
                self.tau = ref_h if self.tau is None else \
                    self.alpha * self.tau + (1 - self.alpha) * ref_h

        # trust weights: flagged Sybil-cluster members are strongly
        # suppressed. We use 1/|g|^2 so larger coordinated groups (more
        # dangerous) are pushed toward zero influence, which is necessary
        # to block backdoors (down-weighting to 1/|g| alone is insufficient
        # because a backdoor implants even at fractional weight).
        weights = [1.0] * n
        for lab, idx in clusters.items():
            if any(i in flagged for i in idx):
                for i in idx:
                    weights[i] = 1.0 / (len(idx) ** 2)

        info = {"labels": labels.tolist(), "cohesions": cohesions,
                "tau": self.tau, "flagged": sorted(flagged)}
        return weights, flagged, info
