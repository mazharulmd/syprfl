"""Mask-based secure aggregation and the SyPrFL weighted-SecAgg construction.

This module implements the two objects the paper relies on in
Section 6.3 (Weighted Secure Aggregation):

  * the pairwise masking of Bonawitz et al. (2017): client :math:`C_i`
    submits :math:`\\widehat{\\Delta}_i = \\Delta_i + \\sum_{j\\neq i} m_{i,j}`
    with :math:`m_{i,j} = -m_{j,i}`, so that
    :math:`\\sum_i \\widehat{\\Delta}_i = \\sum_i \\Delta_i`;

  * the ``Unmask`` operator of Algorithm 2, which is what makes
    *server-side* trust weights compatible with masking. Weighting the
    masked submissions breaks pairwise cancellation, leaving the residual

    .. math::
        \\sum_i \\sum_{j\\neq i} w_i m_{i,j} = \\sum_{i<j} (w_i - w_j)\\, s_{i,j}
        \\;=\\; \\mathsf{Unmask}(\\{w_i\\}),

    which depends only on the public weights and on the pairwise seeds
    recovered through the same threshold-opening mechanism that standard
    SecAgg already uses for dropout recovery. Subtracting it yields
    exactly :math:`\\sum_i w_i \\Delta_i` (Eq. 13).

Two arithmetic backends are provided:

``mode="field"``
    Faithful simulation: updates are encoded as fixed-point integers and
    all masking is done in :math:`\\mathbb{F}_q` (``FIELD_MODULUS``), so
    masks cancel *exactly* and every masked submission is uniform over
    the field, as in the real protocol. Used by the worked example and
    by the exactness tests.

``mode="float"``
    Same algebra over floats: masks are materialized and the residual is
    subtracted explicitly. Cheaper than the field backend and free of
    fixed-point quantization error, but still :math:`O(n^2 d)` per round.

``mode="ideal"``
    Skips materializing the masks and returns the value the two backends
    above provably produce, :math:`\\sum_i w_i \\Delta_i`. Default for the
    experiment grid, where the :math:`O(n^2 d)` mask expansion at
    :math:`n=50`, :math:`d\\approx 7\\times 10^4` would dominate runtime
    without changing a single number. ``tests/test_secagg.py`` pins the
    three backends to the same result.

Neither backend performs the Diffie-Hellman key agreement itself: the
pairwise seeds are drawn from a seeded PRG standing in for
:math:`H(\\mathsf{pk}_j^{\\mathsf{sk}_i})`. What is simulated exactly is
the *information flow* -- the server sees only masked submissions and
the weighted sum -- plus the algebra of the weighted construction.

KEY CONSEQUENCE, unchanged: because individual updates are hidden,
defenses that need per-client plaintext updates (Krum, Median,
FoolsGold, FLTrust) cannot run on this channel. That is the gap SyPrFL
closes by moving detection onto the projection channel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from syprfl.defenses._flatten import delta_to_vector, vector_to_delta

# Mersenne prime field. The field backend does its arithmetic in Python
# integers (object arrays) rather than uint64, so that no intermediate
# product can silently overflow and the fixed-point range stays wide:
# with two encodings multiplied, magnitudes up to q / 2^(2b+1) are
# representable, i.e. about 5.5e5 at the settings below.
FIELD_MODULUS = 2**61 - 1
FIXED_POINT_BITS = 20               # fixed-point scale for encoding


# ----------------------------------------------------------------------
# pairwise seeds  (stand-in for  s_{i,j} = H(pk_j ** sk_i))
# ----------------------------------------------------------------------
def pairwise_seeds(n: int, seed: int | None = 0) -> dict[tuple[int, int], int]:
    """Return the shared seeds ``s_{i,j}`` for every unordered pair i<j.

    In the real protocol each pair derives this value from its
    Diffie-Hellman shared secret; the server only ever learns it through
    threshold reconstruction (dropout recovery), which is exactly the
    channel the weighted construction reuses.
    """
    rng = np.random.default_rng(seed)
    return {
        (i, j): int(rng.integers(1, 2**63 - 1))
        for i in range(n) for j in range(i + 1, n)
    }


def _mask_stream_float(pair_seed: int, d: int) -> torch.Tensor:
    rng = np.random.default_rng(pair_seed)
    return torch.from_numpy(rng.standard_normal(d).astype("float32"))


def _mask_stream_field(pair_seed: int, d: int) -> np.ndarray:
    rng = np.random.default_rng(pair_seed)
    return rng.integers(0, FIELD_MODULUS, size=d, dtype=np.uint64).astype(object)


# ----------------------------------------------------------------------
# fixed-point encoding for the field backend
# ----------------------------------------------------------------------
def encode_field(x: np.ndarray, scale_bits: int = FIXED_POINT_BITS) -> np.ndarray:
    """Encode a real vector as field elements (two's-complement style)."""
    scaled = np.rint(np.asarray(x, dtype=np.float64).ravel() * (1 << scale_bits))
    return np.array([int(v) % FIELD_MODULUS for v in scaled], dtype=object)


def decode_field(v: np.ndarray, scale_bits: int = FIXED_POINT_BITS) -> np.ndarray:
    """Inverse of :func:`encode_field`; field elements above q/2 are negative."""
    out = np.empty(len(v), dtype=np.float64)
    half = FIELD_MODULUS // 2
    scale = float(1 << scale_bits)
    for i, x in enumerate(v):
        x = int(x)
        out[i] = (x - FIELD_MODULUS if x > half else x) / scale
    return out


def _as_field(a) -> np.ndarray:
    return np.asarray(a, dtype=object)


def _fmul(a, b) -> np.ndarray:
    """Modular product of field elements."""
    return np.mod(_as_field(a) * _as_field(b), FIELD_MODULUS)


def _fadd(a, b) -> np.ndarray:
    return np.mod(_as_field(a) + _as_field(b), FIELD_MODULUS)


def _fsub(a, b) -> np.ndarray:
    return np.mod(_as_field(a) + (FIELD_MODULUS - _as_field(b)), FIELD_MODULUS)


# ----------------------------------------------------------------------
# masking
# ----------------------------------------------------------------------
def client_mask(i: int, n: int, seeds, d: int, mode: str = "float"):
    """The total mask ``sum_{j != i} m_{i,j}`` added by client i.

    Signs follow Algorithm 1: ``m_{i,j} = +s_{i,j}`` for ``i < j`` and
    ``-s_{j,i}`` for ``i > j``, so the population sum cancels.
    """
    if mode == "field":
        acc = np.zeros(d, dtype=object)
        for j in range(n):
            if j == i:
                continue
            lo, hi = min(i, j), max(i, j)
            s = _mask_stream_field(seeds[(lo, hi)], d)
            acc = _fadd(acc, s) if i < j else _fsub(acc, s)
        return acc
    acc = torch.zeros(d)
    for j in range(n):
        if j == i:
            continue
        lo, hi = min(i, j), max(i, j)
        s = _mask_stream_float(seeds[(lo, hi)], d)
        acc = acc + s if i < j else acc - s
    return acc


def mask_updates(vecs, seeds, mode: str = "float"):
    """Apply :func:`client_mask` to each client update."""
    n = len(vecs)
    if mode == "ideal":
        return list(vecs)
    if mode == "field":
        d = len(vecs[0])
        return [_fadd(encode_field(vecs[i]), client_mask(i, n, seeds, d, "field"))
                for i in range(n)]
    vecs = [torch.as_tensor(np.asarray(v, dtype="float32")) for v in vecs]
    d = vecs[0].shape[0]
    return [vecs[i] + client_mask(i, n, seeds, d, "float") for i in range(n)]


# ----------------------------------------------------------------------
# Unmask  (Algorithm 2, line 8 / Eq. 12-13)
# ----------------------------------------------------------------------
def unmask(weights, seeds, d: int, mode: str = "float"):
    """``Unmask({w_i}) = sum_{i<j} (w_i - w_j) s_{i,j}``.

    This is the residual left in ``sum_i w_i * masked_i`` once the
    pairwise masks fail to cancel under asymmetric weights. It is a
    deterministic function of the *public* trust weights and the
    reconstructed pairwise seeds, and therefore computable by the server
    without learning any individual update.

    In ``ideal`` mode no masks were applied, so the residual is zero.
    """
    n = len(weights)
    if mode == "ideal":
        return torch.zeros(d)
    if mode == "field":
        w = encode_field(np.asarray(weights, dtype=np.float64))
        acc = np.zeros(d, dtype=object)
        for i in range(n):
            for j in range(i + 1, n):
                coef = _fsub(w[i:i + 1], w[j:j + 1])          # (w_i - w_j)
                s = _mask_stream_field(seeds[(i, j)], d)
                acc = _fadd(acc, _fmul(np.repeat(coef, d), s))
        return acc
    acc = torch.zeros(d)
    for i in range(n):
        for j in range(i + 1, n):
            coef = float(weights[i]) - float(weights[j])
            if coef == 0.0:
                continue
            acc = acc + coef * _mask_stream_float(seeds[(i, j)], d)
    return acc


def weighted_secagg(masked, weights, seeds, mode: str = "float"):
    """Recover ``sum_i w_i * Delta_i`` from masked submissions (Eq. 13).

    The server computes ``S = sum_i w_i * masked_i`` and subtracts
    ``Unmask({w_i})``. In field mode the recovery is exact; in float mode
    it is exact up to floating-point rounding.
    """
    n = len(masked)
    if mode == "ideal":
        d = masked[0].shape[0]
        S = torch.zeros(d)
        for i in range(n):
            S = S + float(weights[i]) * masked[i]
        return S
    if mode == "field":
        d = len(masked[0])
        w = encode_field(np.asarray(weights, dtype=np.float64))
        S = np.zeros(d, dtype=object)
        for i in range(n):
            S = _fadd(S, _fmul(np.repeat(w[i:i + 1], d), masked[i]))
        S = _fsub(S, unmask(weights, seeds, d, mode="field"))
        # two encodings were multiplied, so the result carries scale 2**(2b)
        return decode_field(S, 2 * FIXED_POINT_BITS)
    d = masked[0].shape[0]
    S = torch.zeros(d)
    for i in range(n):
        S = S + float(weights[i]) * masked[i]
    return S - unmask(weights, seeds, d, mode="float")


@dataclass
class WeightedSecAgg:
    """Server-side helper carrying the pairwise seeds across rounds."""
    n_clients: int
    seed: int | None = 0
    mode: str = "ideal"

    def __post_init__(self):
        self.seeds = pairwise_seeds(self.n_clients, self.seed)

    def aggregate_vectors(self, vecs, weights):
        """Mask ``vecs``, then recover their ``weights``-weighted sum."""
        masked = mask_updates(vecs, self.seeds, mode=self.mode)
        out = weighted_secagg(masked, weights, self.seeds, mode=self.mode)
        if self.mode == "field":
            return torch.from_numpy(out.astype("float32"))
        return out


# ----------------------------------------------------------------------
# plain SecAgg baseline
# ----------------------------------------------------------------------
def secagg_aggregate(client_deltas, client_weights, seed=None, mode="ideal"):
    """SecAgg baseline: data-size-weighted mean recovered through masking.

    Uses the same weighted construction (the sample-count weights are
    already asymmetric, so the residual must be removed), which keeps the
    baseline and SyPrFL on an identical aggregation path -- the only
    difference being where the weights come from.
    """
    n = len(client_deltas)
    vecs = [delta_to_vector(d) for d in client_deltas]
    total_w = sum(client_weights)
    norm_w = [w / total_w for w in client_weights]

    engine = WeightedSecAgg(n_clients=n, seed=seed, mode=mode)
    agg = engine.aggregate_vectors(vecs, norm_w)
    return vector_to_delta(agg, client_deltas[0])


def comm_bytes_per_client(d: int, k: int = 0, dtype_bytes: int = 4) -> int:
    """Uplink volume per client: the masked update plus the projection."""
    return dtype_bytes * (d + k)
