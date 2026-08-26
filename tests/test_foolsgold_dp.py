"""The FoolsGold+DP baseline (Reviewer 2, comment 3)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from syprfl.defenses.foolsgold import FoolsGold, foolsgold_weights
from syprfl.defenses.foolsgold_dp import FoolsGoldDP
from syprfl.defenses.registry import capabilities

N, D = 10, 64
MAL = [0, 1, 2]


def _deltas(seed=0):
    """Three identical clones and seven dispersed honest clients."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(0, 0.1, size=D).astype("float32")
    out = []
    for i in range(N):
        v = shared if i in MAL else rng.normal(0, 0.1, size=D).astype("float32")
        out.append({"w": torch.from_numpy(np.array(v, dtype="float32"))})
    return out


def test_foolsgold_weights_suppress_clones():
    H = torch.stack([torch.as_tensor(d["w"]) for d in _deltas()])
    wv = foolsgold_weights(H)
    assert max(wv[i] for i in MAL) < max(wv[i] for i in range(3, N))


@pytest.mark.parametrize("mode", ["aggregate", "projection"])
def test_runs_and_returns_the_right_shape(mode):
    fg = FoolsGoldDP(n_clients=N, mode=mode, k=16, total_rounds=5,
                     records_per_client=500)
    out = fg.aggregate(_deltas(), [100.0] * N)
    assert out["w"].shape == (D,)
    assert torch.isfinite(out["w"]).all()


@pytest.mark.parametrize("mode", ["aggregate", "projection"])
def test_reports_a_privacy_budget(mode):
    fg = FoolsGoldDP(n_clients=N, mode=mode, k=16, total_rounds=5,
                     records_per_client=500)
    fg.aggregate(_deltas(), [100.0] * N)
    assert fg.privacy is not None
    assert fg.privacy.epsilon_total > 0


def test_target_epsilon_sets_the_noise_scale():
    fg = FoolsGoldDP(n_clients=N, mode="projection", k=16, total_rounds=10,
                     target_epsilon=1.0, records_per_client=500)
    fg.aggregate(_deltas(), [100.0] * N)
    assert fg.privacy.epsilon_total == pytest.approx(1.0, rel=0.05)


def test_the_two_modes_are_genuinely_different():
    common = dict(n_clients=N, k=16, total_rounds=5, records_per_client=500)
    a = FoolsGoldDP(mode="aggregate", **common)
    p = FoolsGoldDP(mode="projection", **common)
    out_a = a.aggregate(_deltas(), [100.0] * N)["w"]
    out_p = p.aggregate(_deltas(), [100.0] * N)["w"]
    assert not torch.allclose(out_a, out_p, atol=1e-6)


def test_plaintext_mode_matches_foolsgold_detection():
    """Adding DP to the aggregate must not change who gets suppressed."""
    fg = FoolsGold(n_clients=N)
    fgdp = FoolsGoldDP(n_clients=N, mode="aggregate", agg_clip_C=1e9,
                       total_rounds=5, records_per_client=500)
    deltas = _deltas()
    fg.aggregate(deltas, [100.0] * N)
    fgdp.aggregate(deltas, [100.0] * N)
    assert np.allclose(fg.last_weights, fgdp.last_weights, atol=1e-4)


def test_capabilities_distinguish_the_two_variants():
    """Only the projection variant actually hides individual updates."""
    assert capabilities("foolsgold_dp")["hides_updates"] is False
    assert capabilities("foolsgold_dp")["dp"] is True
    assert capabilities("foolsgold_dp_proj")["hides_updates"] is True


def test_aggregate_mode_adds_noise():
    """Central DP means the same input does not give the same output twice."""
    fg = FoolsGoldDP(n_clients=N, mode="aggregate", noise_sigma=1.0,
                     total_rounds=5, records_per_client=500)
    deltas = _deltas()
    first = fg.aggregate(deltas, [100.0] * N)["w"].clone()
    second = fg.aggregate(deltas, [100.0] * N)["w"]
    assert not torch.allclose(first, second, atol=1e-9)


def test_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="unknown FoolsGold"):
        FoolsGoldDP(mode="magic")
