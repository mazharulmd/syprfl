"""RDP accounting for the projection channel."""
from __future__ import annotations

import math

import pytest

from syprfl.privacy.accountant import (
    budget,
    calibrate_sigma,
    epsilon_rdp,
    jl_distortion,
    operator_norm_bound,
    rdp_gaussian,
    sensitivity,
    sigma_classic,
    sigma_for_budget,
)

D, K = 72000, 64


def test_sensitivity_ordering():
    """isometry <= jl <= operator, and all scale linearly in C."""
    iso = sensitivity(50.0, K, D, mode="isometry")
    jl = sensitivity(50.0, K, D, mode="jl")
    op = sensitivity(50.0, K, D, mode="operator")
    assert iso <= jl <= op
    assert sensitivity(100.0, K, D, mode="jl") == pytest.approx(2 * jl)


def test_jl_distortion_shrinks_with_k():
    assert jl_distortion(1024) < jl_distortion(256) < jl_distortion(64)


def test_operator_norm_is_large_for_wide_projections():
    """The bound the paper quotes is ~sqrt(d/k), not ~1."""
    assert operator_norm_bound(K, D) > 30


def test_record_level_is_far_cheaper_than_client_level():
    client = sensitivity(50.0, K, D, records_per_client=None)
    record = sensitivity(50.0, K, D, records_per_client=4000)
    assert record < client / 1000


def test_epsilon_increases_with_rounds_and_decreases_with_sigma():
    sens = sensitivity(50.0, K, D, records_per_client=4000)
    e30 = epsilon_rdp(0.5, 1e-5, sens, 30)[0]
    e200 = epsilon_rdp(0.5, 1e-5, sens, 200)[0]
    assert e30 < e200
    assert epsilon_rdp(1.0, 1e-5, sens, 30)[0] < e30


def test_composition_is_subadditive_in_sqrt_t():
    """T-fold composition grows slower than linearly (the point of RDP)."""
    sens = sensitivity(50.0, K, D, records_per_client=4000)
    e1 = epsilon_rdp(0.5, 1e-5, sens, 1)[0]
    e100 = epsilon_rdp(0.5, 1e-5, sens, 100)[0]
    assert e100 < 100 * e1


def test_calibrate_sigma_round_trips():
    sens = sensitivity(50.0, K, D, records_per_client=4000)
    sigma = calibrate_sigma(2.0, 1e-5, sens, 30)
    assert epsilon_rdp(sigma, 1e-5, sens, 30)[0] == pytest.approx(2.0, rel=1e-3)


def test_sigma_for_budget_is_monotone():
    sigmas = [sigma_for_budget(eps, 50.0, K, D, 30, records_per_client=4000)
              for eps in (0.5, 1.0, 2.0, 4.0)]
    assert sigmas == sorted(sigmas, reverse=True)


def test_rdp_is_linear_in_order_and_rounds():
    assert rdp_gaussian(4.0, 1.0, 1.0, 2) == pytest.approx(
        2 * rdp_gaussian(4.0, 1.0, 1.0, 1))
    assert rdp_gaussian(8.0, 1.0, 1.0) == pytest.approx(
        2 * rdp_gaussian(4.0, 1.0, 1.0))


def test_rdp_beats_the_classic_calibration_at_one_round():
    """The RDP accountant is never looser than Eq. (4) for eps <= 1."""
    sens, delta = 1.0, 1e-5
    sigma = sigma_classic(1.0, delta, sens)
    assert epsilon_rdp(sigma, delta, sens, 1)[0] <= 1.0 + 1e-9


def test_budget_reports_both_granularities():
    client = budget(0.5, 50.0, K, D, 30)
    record = budget(0.5, 50.0, K, D, 30, records_per_client=4000)
    assert record.epsilon_total < client.epsilon_total
    assert record.as_row()["dp_unit"] == "record"
    assert client.as_row()["dp_unit"] == "client"
    assert math.isfinite(record.epsilon_total)
    assert "eps_total" in record.summary()


def test_paper_settings_are_single_digit_only_at_record_level():
    """sigma=0.5, C=50, T=200 -- the deployment of Section 8.2."""
    record = budget(0.5, 50.0, K, D, 200, records_per_client=4000)
    client = budget(0.5, 50.0, K, D, 200)
    assert record.epsilon_total < 10          # comparable to the quoted 7.8
    assert client.epsilon_total > 1e3         # not a meaningful guarantee
