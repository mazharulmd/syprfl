"""Section 7 bounds and their empirical counterparts."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from syprfl.analysis.bounds import (
    cohesion_stats,
    detection_metrics,
    empirical_bias_ratio,
    epsilon_fn,
    fn_bound,
    fp_bound,
    honest_dispersion,
    kappa,
    kappa_floor,
    total_weight,
)


def _deltas(n=10, d=16, mal=(0, 1, 2), seed=0):
    """Honest updates scattered around a mean, malicious ones identical."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(3.0, 0.01, size=d).astype("float32")
    out = []
    for i in range(n):
        v = shared if i in mal else rng.normal(0, 1.0, size=d).astype("float32")
        out.append({"w": torch.from_numpy(np.array(v, dtype="float32"))})
    return out


def test_detection_bounds_decay_with_group_size():
    assert fp_bound(8, 10.0, 5.0, 1.0) < fp_bound(2, 10.0, 5.0, 1.0)
    assert fn_bound(8, 1.0, 5.0, 1.0) < fn_bound(2, 1.0, 5.0, 1.0)


def test_bounds_are_vacuous_without_separation():
    """No margin -> the bound gives no information, rather than a wrong one."""
    assert fp_bound(5, 4.0, 5.0, 1.0) == 1.0     # mu_H below the threshold
    assert fn_bound(5, 6.0, 5.0, 1.0) == 1.0     # mu_S above the threshold


def test_bounds_tighten_as_noise_falls():
    assert fn_bound(4, 1.0, 5.0, 0.5) < fn_bound(4, 1.0, 5.0, 2.0)


def test_total_weight_gives_a_flagged_group_the_weight_of_one_client():
    """Eq. (11) with p=1: |g| members at 1/|g| each sum to 1."""
    assert total_weight(10, 3, [3], trust_power=1.0) == pytest.approx(8.0)
    # p=2 suppresses harder, so the group carries less than one client
    assert total_weight(10, 3, [3], trust_power=2.0) < 8.0


def test_kappa_decreases_with_stronger_suppression_and_more_clients():
    k1 = kappa(10, 3, [3], agg_clip_C=15.0, sigma_H=1.0, trust_power=1.0)
    k2 = kappa(10, 3, [3], agg_clip_C=15.0, sigma_H=1.0, trust_power=2.0)
    k3 = kappa(100, 30, [30], agg_clip_C=15.0, sigma_H=1.0, trust_power=1.0)
    assert k2 < k1
    assert k3 < k1


def test_kappa_does_not_vanish_under_perfect_detection():
    """The floor the theorem's 'kappa -> 0' phrasing misses."""
    floor = kappa_floor(50, 15, 1, agg_clip_C=15.0, sigma_H=1.0)
    assert floor > 0


def test_epsilon_fn_vanishes_with_the_false_negative_rate():
    assert epsilon_fn(10, 3, [3], 0.0, 15.0, 1.0) == 0.0
    assert epsilon_fn(10, 3, [3], 0.5, 15.0, 1.0) > 0.0


def test_detection_metrics_on_a_perfect_and_an_empty_flagging():
    perfect = detection_metrics({0, 1, 2}, [0, 1, 2], 10)
    assert perfect["det_precision"] == 1.0
    assert perfect["det_recall"] == 1.0
    assert perfect["det_f1"] == 1.0
    missed = detection_metrics(set(), [0, 1, 2], 10)
    assert missed["det_recall"] == 0.0
    assert missed["det_fn"] == 3
    clean = detection_metrics(set(), [], 10)          # no attack, none flagged
    assert clean["det_precision"] == 1.0 and clean["det_recall"] == 1.0


def test_cohesion_stats_separates_coordinated_from_dispersed():
    rng = np.random.default_rng(0)
    P = np.vstack([np.tile(rng.normal(0, 1, size=8), (3, 1)),   # a tight group
                   rng.normal(0, 5, size=(7, 8))])              # dispersed
    tight = cohesion_stats(P, [0, 1, 2])["mean"]
    loose = cohesion_stats(P, range(3, 10))["mean"]
    assert tight < loose


def test_bias_ratio_is_zero_for_an_honest_only_aggregate():
    deltas = _deltas(mal=())
    honest = list(range(len(deltas)))
    weights = [1.0] * len(deltas)
    ratio = empirical_bias_ratio(deltas, weights, honest)
    assert ratio == pytest.approx(0.0, abs=1e-5)


def test_bias_ratio_grows_when_malicious_weight_is_not_suppressed():
    deltas = _deltas()
    honest = list(range(3, 10))
    unsuppressed = empirical_bias_ratio(deltas, [1.0] * 10, honest)
    suppressed = empirical_bias_ratio(
        deltas, [1 / 3, 1 / 3, 1 / 3] + [1.0] * 7, honest)
    assert suppressed < unsuppressed


def test_honest_dispersion_is_positive_and_scale_aware():
    deltas = _deltas(mal=())
    s = honest_dispersion(deltas, list(range(10)))
    assert s > 0
    doubled = [{"w": d["w"] * 2} for d in deltas]
    assert honest_dispersion(doubled, list(range(10))) == pytest.approx(2 * s,
                                                                       rel=1e-4)
