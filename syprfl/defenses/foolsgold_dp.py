"""FoolsGold + DP: the direct comparison point Reviewer 2 asked for (comment 3).

FoolsGold is the Sybil-aware baseline; SyPrFL's claim is that it adds
privacy *without* losing Sybil detection. The natural way to challenge
that claim is to ask what happens if you simply bolt differential privacy
onto FoolsGold, so two variants are provided -- the two ways that bolting
can be done, both of which fall short in a different, measurable way.

``mode="aggregate"`` -- **FoolsGold + central DP.**
    Per-client updates are clipped and FoolsGold-weighted exactly as in
    the original, and Gaussian noise calibrated to the same budget as
    SyPrFL's projection channel is added to the *aggregate*. Detection is
    unaffected (it still runs on plaintext), so this variant matches
    FoolsGold's robustness -- and shows what DP alone costs in utility.
    What it does *not* provide is what the paper is about: the server
    still sees every individual update, so the gradient-inversion surface
    is untouched. DP on the output does not hide the inputs.

``mode="projection"`` -- **FoolsGold on the private channel.**
    The server sees only the DP projections (as under SyPrFL) and runs
    FoolsGold's cosine-similarity weighting on those, weighting the masked
    channel with the result. This is the variant that tests whether
    DP-PCC is *needed*: if cosine similarity on noisy k-dimensional
    projections detected Sybils just as well, the cohesion primitive
    would be redundant. It is the honest ablation of the paper's central
    design choice, and unlike ``"aggregate"`` it is genuinely
    privacy-preserving.

Both are stateful (FoolsGold accumulates history across rounds).
"""
from __future__ import annotations

import numpy as np
import torch

from syprfl.defenses._flatten import delta_to_vector, vector_to_delta
from syprfl.defenses.dppcc import clip_delta, make_projection, project_updates
from syprfl.defenses.foolsgold import FLAG_THRESHOLD, foolsgold_weights
from syprfl.defenses.secagg import WeightedSecAgg
from syprfl.privacy.accountant import budget as dp_budget
from syprfl.privacy.accountant import sigma_for_budget
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)


class FoolsGoldDP:
    def __init__(self, n_clients=None, mode="aggregate", k=64,
                 clip_C=50.0, agg_clip_C=15.0, noise_sigma=0.5,
                 epsilon=1e-5, confidence=1.0, seed=42,
                 target_epsilon=None, delta=1e-5, total_rounds=None,
                 records_per_client=None, sensitivity_mode="jl",
                 secagg_mode="ideal"):
        if mode not in ("aggregate", "projection"):
            raise ValueError(f"unknown FoolsGold+DP mode {mode!r}")
        self.mode = mode
        self.n_clients = n_clients
        self.k = k
        self.clip_C = clip_C
        self.agg_clip_C = agg_clip_C
        self.noise_sigma = noise_sigma
        self.epsilon = epsilon
        self.confidence = confidence
        self.seed = seed
        self.target_epsilon = target_epsilon
        self.delta = delta
        self.total_rounds = total_rounds
        self.records_per_client = records_per_client
        self.sensitivity_mode = sensitivity_mode
        self.secagg_mode = secagg_mode

        self.rng = np.random.default_rng(seed)
        self.Pi = None
        self.privacy = None
        self.history = None
        self._secagg = None
        self.last_weights: list[float] = []
        self.last_flagged: set[int] = set()
        self.last_info: dict = {}

    # ------------------------------------------------------------------
    def _calibrate(self, d):
        rounds = self.total_rounds or 1
        if self.target_epsilon is not None:
            self.noise_sigma = sigma_for_budget(
                self.target_epsilon, self.clip_C, self.k, d, rounds,
                delta=self.delta, sensitivity_mode=self.sensitivity_mode,
                records_per_client=self.records_per_client)
        self.privacy = dp_budget(
            self.noise_sigma, self.clip_C, self.k, d, rounds,
            delta=self.delta, sensitivity_mode=self.sensitivity_mode,
            records_per_client=self.records_per_client)

    def _engine(self, n):
        if self._secagg is None or self._secagg.n_clients != n:
            self._secagg = WeightedSecAgg(n_clients=n, seed=self.seed,
                                          mode=self.secagg_mode)
        return self._secagg

    # ------------------------------------------------------------------
    def aggregate(self, client_deltas, client_weights):
        n = len(client_deltas)
        d = delta_to_vector(client_deltas[0]).shape[0]
        if self.privacy is None:
            self._calibrate(d)

        if self.mode == "projection":
            if self.Pi is None:
                self.Pi = make_projection(d, self.k, self.seed)
            feats = project_updates(client_deltas, self.Pi, self.clip_C,
                                    self.noise_sigma, self.rng)   # (n x k)
            feats = torch.from_numpy(feats.astype("float32"))
        else:
            feats = torch.stack([clip_delta(delta_to_vector(dd), self.agg_clip_C)
                                 for dd in client_deltas])         # (n x d)

        if self.history is None or self.history.shape != feats.shape:
            self.history = torch.zeros_like(feats)
        self.history = self.history + feats

        wv = foolsgold_weights(self.history, self.epsilon, self.confidence)
        self.last_weights = [float(x) for x in wv]
        self.last_flagged = {i for i, w in enumerate(wv) if w < FLAG_THRESHOLD}
        self.last_info = {"weights": self.last_weights, "mode": self.mode}

        combined = np.asarray(wv, dtype=np.float64) * np.asarray(
            client_weights, dtype=np.float64)
        if combined.sum() <= self.epsilon:
            combined = np.asarray(client_weights, dtype=np.float64)
        nw = (combined / combined.sum()).tolist()

        vecs = [clip_delta(delta_to_vector(dd), self.agg_clip_C)
                for dd in client_deltas]

        if self.mode == "projection":
            # weights came from the private channel, so the aggregation
            # channel can stay masked -- same path as SyPrFL.
            agg = self._engine(n).aggregate_vectors(vecs, nw)
        else:
            # plaintext weighting, then central DP noise on the aggregate.
            agg = torch.zeros_like(vecs[0])
            for i in range(n):
                agg = agg + nw[i] * vecs[i]
            noise_std = self.noise_sigma * self.agg_clip_C / n
            agg = agg + torch.from_numpy(
                self.rng.normal(0, noise_std, size=tuple(agg.shape))
                .astype("float32"))
        return vector_to_delta(agg, client_deltas[0])
