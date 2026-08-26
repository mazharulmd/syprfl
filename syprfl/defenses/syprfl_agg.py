"""SyPrFL aggregator: DP-PCC detection + weighted secure aggregation.

Combines the two channels of the protocol:

  * the *projection* channel (:mod:`syprfl.defenses.dppcc`) clips each
    update at ``clip_C`` (the paper's :math:`C=50`), projects it, adds DP
    noise, and returns a trust weight per client;
  * the *aggregation* channel clips the same update at ``agg_clip_C``
    (the paper's :math:`C=15`), masks it, and recovers the trust-weighted
    sum through :func:`syprfl.defenses.secagg.weighted_secagg` -- i.e.
    Eq. (13), residual subtraction included, rather than a plain weighted
    mean standing in for it.

Why two clipping bounds (Reviewer 2, comment 18): the two channels are
calibrated against different objectives, and the same value cannot serve
both.

  * The projection bound sits inside the *detection* statistic. Cohesion
    is measured in projection space, so the bound has to stay above the
    natural norm of an honest update; clipping honest updates hard
    compresses every projection toward the origin and shrinks the honest
    dispersion :math:`\\rho_H` that the cohesion test needs, pushing
    honest and Sybil cohesion together. It is the *sensitivity* term in
    the DP calibration, so raising it costs privacy but not utility.
  * The aggregation bound sits inside the *update* that is applied to the
    model. It is the only thing limiting how far one client can move the
    global model, so it wants to be as small as the honest update norms
    allow: it is the robustness knob, and it costs utility, not privacy.

``scripts/run_ablation.py --sweep clip`` measures the pair, so the choice
can be reported as a measurement instead of an assertion.
"""
from __future__ import annotations

from syprfl.defenses._flatten import delta_to_vector, vector_to_delta
from syprfl.defenses.dppcc import DPPCC, clip_delta
from syprfl.defenses.secagg import WeightedSecAgg
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)


class SyPrFL:
    def __init__(self, k=64, clip_C=50.0, noise_sigma=0.5, gamma=1.5,
                 alpha=0.8, min_cluster_size=2, seed=42, verbose=False,
                 agg_clip_C=15.0, t_cal=5, tau_mode="global",
                 trim_frac=0.25, trust_power=1.0, target_epsilon=None,
                 delta=1e-5, total_rounds=None, records_per_client=None,
                 sensitivity_mode="jl", secagg_mode="ideal",
                 n_clients=None):
        self.dppcc = DPPCC(k=k, clip_C=clip_C, noise_sigma=noise_sigma,
                           gamma=gamma, alpha=alpha,
                           min_cluster_size=min_cluster_size, seed=seed,
                           t_cal=t_cal, tau_mode=tau_mode,
                           trim_frac=trim_frac, trust_power=trust_power,
                           target_epsilon=target_epsilon, delta=delta,
                           total_rounds=total_rounds,
                           records_per_client=records_per_client,
                           sensitivity_mode=sensitivity_mode)
        self.verbose = verbose
        self.agg_clip_C = agg_clip_C
        self.secagg_mode = secagg_mode
        self.seed = seed
        self._secagg = None if n_clients is None else WeightedSecAgg(
            n_clients=n_clients, seed=seed, mode=secagg_mode)

        # exposed for the training loop's detection / bias metrics
        self.last_flagged: set[int] = set()
        self.last_weights: list[float] = []
        self.last_info: dict = {}

    # ------------------------------------------------------------------
    @property
    def privacy(self):
        """The :class:`PrivacyBudget` of this run (available after round 1)."""
        return self.dppcc.privacy

    def _engine(self, n):
        if self._secagg is None or self._secagg.n_clients != n:
            self._secagg = WeightedSecAgg(n_clients=n, seed=self.seed,
                                          mode=self.secagg_mode)
        return self._secagg

    def aggregate(self, client_deltas, client_weights):
        n = len(client_deltas)
        trust, flagged, info = self.dppcc.detect(client_deltas)
        self.last_flagged = flagged
        self.last_weights = list(trust)
        self.last_info = info
        if self.verbose:
            logger.info("DP-PCC round %d%s: flagged %s (tau=%.4g, thr=%.4g)",
                        info["round"], " [calibrating]" if info["calibrating"] else "",
                        sorted(flagged), info["tau"] or float("nan"),
                        info["threshold"] or float("nan"))

        # trust weights combined with data-size weights, then normalized
        combined = [trust[i] * client_weights[i] for i in range(n)]
        total = sum(combined)
        if total <= 1e-12:
            combined = list(client_weights)
            total = sum(combined)
        nw = [c / total for c in combined]

        # aggregation channel: clip, mask, recover the weighted sum (Eq. 13)
        vecs = [clip_delta(delta_to_vector(d), self.agg_clip_C)
                for d in client_deltas]
        agg = self._engine(n).aggregate_vectors(vecs, nw)
        return vector_to_delta(agg, client_deltas[0])
