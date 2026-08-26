"""DP-PCC: Differentially-Private Projection Cluster Cohesion (Sec. 6.1).

Core SyPrFL detection primitive, following Algorithm 2 of the paper:

  1. clip each update to ``clip_C``, project through the public ``Pi``
     (k x d) and add Gaussian DP noise;
  2. cluster the noisy projections with HDBSCAN;
  3. compute each cluster's cohesion, Eq. (9)
     ``C_g = mean_{i<j in g} ||P_i - P_j||``;
  4. flag clusters with ``C_g < tau/gamma``;
  5. assign trust weight ``1/|g|**p`` to flagged members (``p=1`` is
     Eq. (11)), ``1`` otherwise;
  6. update the baseline ``tau <- alpha tau + (1-alpha) median(C_g)``,
     Eq. (14).

Two things this module now implements that the earlier version left
implicit, both of which reviewers asked about:

**The calibration window is explicit** (``t_cal``, default 5, as in
Section 6.4). For the first ``t_cal`` rounds every client keeps
``w_i = 1`` and the baseline only accumulates; flagging starts afterwards.
This makes the window a real, analysable object rather than a paper-only
device -- and it is an attack surface, since an adversary that submits
tightly-coordinated updates *during* calibration drags ``tau`` down and
buys itself a lower flagging threshold for the rest of training. Attack
``A7_calibration`` exercises exactly that, and ``tau_mode`` selects the
statistic used to resist it:

``"global"``   default. EMA of the *median pairwise projection distance
               over the whole population*. This is the statistic
               Definition 5 actually speaks about -- a floor
               :math:`\rho_H` on honest pairwise distances -- and unlike
               the cluster-cohesion variants it stays well defined in the
               regime the paper itself describes, where honest non-IID
               clients are dispersed and HDBSCAN returns them as noise
               points so that the *only* cluster in the round is the Sybil
               group. With cluster-only statistics that round has
               ``median(C_g) = C_Sybil`` and the group can never be
               flagged; the population statistic has no such blind spot.
``"median"``   Eq. (14) exactly as published: EMA of the median
               per-cluster cohesion. Kept for comparability.
``"max"``      track the largest per-cluster cohesion. Harder to drag
               down, but it inflates ``tau`` on heterogeneous rounds and
               so raises false positives.
``"trimmed"``  drop the lowest ``trim_frac`` of per-cluster cohesions
               before averaging.
``"global_trimmed"`` population statistic restricted to its upper
               ``1 - trim_frac`` quantile: the A7 mitigation, since a
               coordinated minority can only contribute small pairwise
               distances and is trimmed away even during calibration.

**The DP noise can be set by budget rather than by hand.** Passing
``target_epsilon`` calibrates ``noise_sigma`` through the RDP accountant
in :mod:`syprfl.privacy.accountant`, so a run can be described by the
privacy it provides instead of by an uninterpretable noise scale.
"""
from __future__ import annotations

import numpy as np
import torch

try:
    import hdbscan
    _HAS_HDBSCAN = True
except Exception:                                        # pragma: no cover
    _HAS_HDBSCAN = False

from syprfl.defenses._flatten import delta_to_vector
from syprfl.privacy.accountant import budget as dp_budget
from syprfl.privacy.accountant import sigma_for_budget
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
    """Mean pairwise euclidean distance within a set of points, Eq. (9)."""
    if len(points) < 2:
        return float("inf")
    diff = points[:, None, :] - points[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(len(points), k=1)
    return float(d[iu].mean())


class DPPCC:
    """Stateful DP-PCC detector (carries ``tau`` and the round counter)."""

    def __init__(self, k=64, clip_C=50.0, noise_sigma=0.5, gamma=1.5,
                 alpha=0.8, min_cluster_size=2, seed=42, d=None,
                 t_cal=5, tau_mode="global", trim_frac=0.25,
                 trust_power=1.0, target_epsilon=None, delta=1e-5,
                 total_rounds=None, records_per_client=None,
                 sensitivity_mode="jl"):
        self.k = k
        self.clip_C = clip_C
        self.noise_sigma = noise_sigma
        self.gamma = gamma
        self.alpha = alpha
        self.min_cluster_size = min_cluster_size
        self.seed = seed
        self.Pi = None
        self.d = d
        self.tau = None              # EMA cohesion baseline
        self.rng = np.random.default_rng(seed)

        self.t_cal = int(t_cal)
        self.tau_mode = tau_mode
        self.trim_frac = trim_frac
        self.trust_power = float(trust_power)
        self.round_idx = 0

        # privacy: either an explicit sigma, or a sigma calibrated to a
        # target cumulative budget over `total_rounds`.
        self.target_epsilon = target_epsilon
        self.delta = delta
        self.total_rounds = total_rounds
        self.records_per_client = records_per_client
        self.sensitivity_mode = sensitivity_mode
        self.privacy = None          # PrivacyBudget, filled once d is known

    # ------------------------------------------------------------------
    def _ensure_pi(self, d):
        if self.Pi is None:
            self.d = d
            self.Pi = make_projection(d, self.k, self.seed)
            self._calibrate_privacy(d)

    def _calibrate_privacy(self, d):
        """Resolve sigma <-> epsilon once the model dimension is known."""
        rounds = self.total_rounds or 1
        if self.target_epsilon is not None:
            self.noise_sigma = sigma_for_budget(
                self.target_epsilon, self.clip_C, self.k, d, rounds,
                delta=self.delta, sensitivity_mode=self.sensitivity_mode,
                records_per_client=self.records_per_client)
            logger.info("DP-PCC: sigma=%.4g calibrated for eps=%.3g over "
                        "T=%d rounds", self.noise_sigma, self.target_epsilon,
                        rounds)
        self.privacy = dp_budget(
            self.noise_sigma, self.clip_C, self.k, d, rounds,
            delta=self.delta, sensitivity_mode=self.sensitivity_mode,
            records_per_client=self.records_per_client)

    # ------------------------------------------------------------------
    @staticmethod
    def _pairwise(P):
        """All pairwise distances among the rows of ``P``."""
        if len(P) < 2:
            return np.empty(0)
        diff = P[:, None, :] - P[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        iu = np.triu_indices(len(P), k=1)
        return dist[iu]

    def _summarize(self, vals):
        vals = np.asarray(sorted(vals), dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return None
        if self.tau_mode == "max":
            return float(vals.max())
        if self.tau_mode in ("trimmed", "global_trimmed"):
            cut = int(np.floor(self.trim_frac * len(vals)))
            kept = vals[cut:] if cut < len(vals) else vals
            return float(kept.mean())
        return float(np.median(vals))

    def _tau_statistic(self, P, clusters, cohesions, flagged, calibrating):
        """The per-round dispersion reference fed into the EMA of Eq. (14)."""
        if self.tau_mode in ("global", "global_trimmed"):
            keep = [i for i in range(len(P)) if calibrating or i not in flagged]
            return self._summarize(self._pairwise(P[keep]))
        vals = [c for lab, c in cohesions.items()
                if calibrating or not any(i in flagged for i in clusters[lab])]
        return self._summarize(vals)

    def detect(self, client_deltas):
        """Return ``(trust_weights, flagged, info)`` for one round."""
        self.round_idx += 1
        n = len(client_deltas)
        d = delta_to_vector(client_deltas[0]).shape[0]
        self._ensure_pi(d)

        P = project_updates(client_deltas, self.Pi, self.clip_C,
                            self.noise_sigma, self.rng)

        if _HAS_HDBSCAN and n >= 4:
            cl = hdbscan.HDBSCAN(min_cluster_size=self.min_cluster_size,
                                 metric="euclidean")
            labels = cl.fit_predict(P)
        else:                                    # pragma: no cover
            labels = np.zeros(n, dtype=int)      # fallback: single cluster

        clusters = {}
        for i, lab in enumerate(labels):
            if lab < 0:        # HDBSCAN noise points = singletons (honest)
                continue
            clusters.setdefault(lab, []).append(i)

        cohesions = {lab: cluster_cohesion(P[idx])
                     for lab, idx in clusters.items()
                     if len(idx) >= self.min_cluster_size}

        calibrating = self.round_idx <= self.t_cal
        flagged: set[int] = set()
        if cohesions and not calibrating and self.tau is not None:
            thresh = self.tau / self.gamma
            for lab, idx in clusters.items():
                if lab in cohesions and cohesions[lab] < thresh:
                    flagged.update(idx)

        # Baseline update, Eq. (14). During calibration everything
        # contributes; afterwards flagged clients are excluded so that a
        # suppressed Sybil group cannot keep dragging the baseline down.
        stat = self._tau_statistic(P, clusters, cohesions, flagged, calibrating)
        if stat is not None:
            self.tau = stat if self.tau is None else \
                self.alpha * self.tau + (1 - self.alpha) * stat

        # Trust weights, Eq. (11): a flagged group of size |g| is cut to
        # 1/|g| per member, so the whole group carries the weight of one
        # honest client. trust_power > 1 suppresses harder (ablation).
        weights = [1.0] * n
        for lab, idx in clusters.items():
            if any(i in flagged for i in idx):
                w = 1.0 / (len(idx) ** self.trust_power)
                for i in idx:
                    weights[i] = w

        info = {"labels": labels.tolist(), "cohesions": cohesions,
                "tau": self.tau, "flagged": sorted(flagged),
                "calibrating": calibrating, "round": self.round_idx,
                "threshold": (None if self.tau is None
                              else self.tau / self.gamma),
                "projections": P}
        return weights, flagged, info
