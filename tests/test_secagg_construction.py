"""The weighted secure-aggregation construction of Section 6.3."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from syprfl.defenses.secagg import (
    WeightedSecAgg,
    client_mask,
    decode_field,
    encode_field,
    mask_updates,
    pairwise_seeds,
    secagg_aggregate,
    unmask,
    weighted_secagg,
)


def _vectors(n=5, d=7, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 0.5, size=d) for _ in range(n)]


def test_masks_cancel_over_the_population():
    n, d = 6, 9
    seeds = pairwise_seeds(n, 123)
    total = sum(client_mask(i, n, seeds, d, mode="float") for i in range(n))
    assert torch.allclose(total, torch.zeros(d), atol=1e-5)


def test_equal_weights_leave_no_residual():
    n, d = 5, 8
    seeds = pairwise_seeds(n, 7)
    residual = unmask([1.0] * n, seeds, d, mode="float")
    assert torch.allclose(residual, torch.zeros(d), atol=1e-6)


@pytest.mark.parametrize("mode", ["float", "field"])
def test_weighted_recovery_is_exact(mode):
    """Eq. (13): S - Unmask({w_i}) == sum_i w_i Delta_i."""
    n, d = 5, 7
    vecs = _vectors(n, d)
    weights = [1.0, 0.5, 0.5, 1.0, 0.25]
    seeds = pairwise_seeds(n, 2026)

    masked = mask_updates(vecs, seeds, mode=mode)
    got = weighted_secagg(masked, weights, seeds, mode=mode)
    got = np.asarray(got if isinstance(got, np.ndarray) else got.numpy())
    want = sum(w * v for w, v in zip(weights, vecs))
    tol = 1e-4 if mode == "field" else 1e-5
    assert np.allclose(got, want, atol=tol)


def test_naive_weighting_is_corrupted_without_unmask():
    """Weighting masked submissions without the residual gives the wrong sum."""
    n, d = 4, 6
    vecs = _vectors(n, d)
    weights = [1.0, 0.5, 0.5, 1.0]
    seeds = pairwise_seeds(n, 11)
    masked = mask_updates(vecs, seeds, mode="float")
    naive = sum(w * m for w, m in zip(weights, masked)).numpy()
    want = sum(w * v for w, v in zip(weights, vecs))
    assert not np.allclose(naive, want, atol=1e-3)


def test_masked_submission_hides_the_update():
    """A single masked submission carries none of the plaintext."""
    n, d = 5, 64
    vecs = _vectors(n, d, seed=3)
    seeds = pairwise_seeds(n, 5)
    masked = mask_updates(vecs, seeds, mode="float")
    for v, m in zip(vecs, masked):
        # the mask dominates: correlation with the plaintext is negligible
        c = np.corrcoef(np.asarray(v), m.numpy())[0, 1]
        assert abs(c) < 0.5


def test_field_encoding_roundtrip():
    x = np.array([-3.5, 0.0, 1.25, 100.75])
    assert np.allclose(decode_field(encode_field(x)), x, atol=1e-5)


def test_backends_agree():
    """ideal / float / field produce the same aggregate."""
    n, d = 5, 12
    vecs = _vectors(n, d, seed=9)
    weights = [1.0, 0.5, 0.5, 1.0, 1.0]
    outs = []
    for mode in ("ideal", "float", "field"):
        engine = WeightedSecAgg(n_clients=n, seed=31, mode=mode)
        out = engine.aggregate_vectors(
            [torch.as_tensor(np.asarray(v, dtype="float32")) for v in vecs],
            weights)
        outs.append(np.asarray(out.numpy() if hasattr(out, "numpy") else out))
    assert np.allclose(outs[0], outs[1], atol=1e-5)
    assert np.allclose(outs[0], outs[2], atol=1e-4)


def test_secagg_aggregate_matches_weighted_mean():
    n, d = 4, 5
    rng = np.random.default_rng(1)
    deltas = [{"w": torch.from_numpy(rng.normal(0, 1, size=d).astype("float32")),
               "n": torch.tensor(3)} for _ in range(n)]
    counts = [10.0, 20.0, 30.0, 40.0]
    out = secagg_aggregate(deltas, counts)
    total = sum(counts)
    want = sum((c / total) * d_["w"] for c, d_ in zip(counts, deltas))
    assert torch.allclose(out["w"], want, atol=1e-5)
    assert out["n"].dtype == torch.int64      # integer buffers pass through
