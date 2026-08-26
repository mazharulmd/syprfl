"""DP-PCC: calibration window, baseline statistics, and trust weights."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from syprfl.attacks.attacks import AttackContext, build_attack
from syprfl.defenses.dppcc import DPPCC, cluster_cohesion, make_projection

N, D = 12, 40
MAL = [0, 1, 2, 3]


def _round_deltas(seed=0, coordinated=True):
    """Four coordinated clients plus eight dispersed honest ones."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(0, 1.0, size=D).astype("float32")
    out = []
    for i in range(N):
        if i in MAL and coordinated:
            v = shared * 5.0
        else:
            v = rng.normal(0, 1.0, size=D).astype("float32") * 5.0
        out.append({"w": torch.from_numpy(np.array(v, dtype="float32"))})
    return out


def _run(detector, rounds=10, coordinated=True):
    flags = []
    for r in range(rounds):
        _, flagged, info = detector.detect(_round_deltas(seed=r,
                                                         coordinated=coordinated))
        flags.append((info["calibrating"], set(flagged)))
    return flags


def test_no_flagging_during_the_calibration_window():
    det = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=4, seed=1)
    flags = _run(det, rounds=6)
    for calibrating, flagged in flags[:4]:
        assert calibrating is True
        assert flagged == set()
    assert flags[4][0] is False


def test_t_cal_zero_still_defers_until_a_baseline_exists():
    """Round 1 has no tau yet, so nothing can be flagged against it."""
    det = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=0, seed=1)
    _, flagged, info = det.detect(_round_deltas(seed=0))
    assert info["calibrating"] is False
    assert flagged == set()
    assert det.tau is not None


def test_coordinated_group_is_flagged_after_calibration():
    det = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=3, seed=1)
    flags = _run(det, rounds=10)
    post = [f for calibrating, f in flags if not calibrating]
    assert any(set(MAL) <= f for f in post)


def test_dispersed_clients_are_not_flagged():
    det = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=3, seed=1)
    flags = _run(det, rounds=10, coordinated=False)
    post = [f for calibrating, f in flags if not calibrating]
    assert all(len(f) == 0 for f in post)


def test_trust_weight_matches_equation_11():
    det = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=2,
                trust_power=1.0, seed=1)
    for r in range(8):
        weights, flagged, _ = det.detect(_round_deltas(seed=r))
    if flagged:
        size = len(flagged)
        for i in flagged:
            assert weights[i] == pytest.approx(1.0 / size)
        assert sum(weights[i] for i in flagged) == pytest.approx(1.0)


def test_trust_power_suppresses_harder():
    common = dict(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=2,
                  seed=1)
    w1 = w2 = None
    for power, sink in ((1.0, "w1"), (2.0, "w2")):
        det = DPPCC(trust_power=power, **common)
        for r in range(8):
            weights, flagged, _ = det.detect(_round_deltas(seed=r))
        if sink == "w1":
            w1, f1 = weights, flagged
        else:
            w2, f2 = weights, flagged
    if f1 and f2:
        assert min(w2) < min(w1)


def test_population_statistic_survives_a_sybil_only_cluster():
    """The regime where the published cluster-median rule cannot fire.

    Honest clients are dispersed, so HDBSCAN returns them as noise and the
    only cluster in the round is the Sybil group; a median over cluster
    cohesions is then the Sybil cohesion itself.
    """
    glob = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=2,
                 tau_mode="global", seed=1)
    med = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=2,
                tau_mode="median", seed=1)
    g_flags = [f for c, f in _run(glob, rounds=10) if not c]
    m_flags = [f for c, f in _run(med, rounds=10) if not c]
    assert sum(len(f) for f in g_flags) > sum(len(f) for f in m_flags)


def test_calibration_poisoning_lowers_the_threshold():
    """A7: coordinating *during* calibration buys a lower threshold."""
    thresholds = {}
    for attack_active in (False, True):
        det = DPPCC(k=16, clip_C=50.0, noise_sigma=0.01, gamma=1.5, t_cal=4,
                    tau_mode="global", seed=1)
        for r in range(6):
            # during calibration the attacker either coordinates (A7) or not
            coordinated = attack_active or r >= 4
            _, _, info = det.detect(_round_deltas(seed=r,
                                                  coordinated=coordinated))
        thresholds[attack_active] = info["threshold"]
    assert thresholds[True] < thresholds[False]


def test_target_epsilon_sets_the_noise_scale():
    det = DPPCC(k=64, clip_C=50.0, target_epsilon=1.0, total_rounds=30,
                records_per_client=4000, t_cal=1, seed=1)
    det.detect(_round_deltas())
    assert det.privacy is not None
    assert det.privacy.epsilon_total == pytest.approx(1.0, rel=0.05)
    assert det.noise_sigma > 0


def test_cohesion_and_projection_helpers():
    assert cluster_cohesion(np.zeros((1, 4))) == float("inf")
    assert cluster_cohesion(np.zeros((3, 4))) == 0.0
    Pi = make_projection(D, 8, seed=3)
    assert Pi.shape == (8, D)
    # a random projection is approximately norm-preserving (JL)
    v = torch.from_numpy(np.random.default_rng(0).normal(0, 1, size=D)
                         .astype("float32"))
    assert float((Pi @ v).norm()) == pytest.approx(float(v.norm()), rel=0.5)


def test_a7_is_benign_during_calibration_and_hostile_after():
    attack = build_attack("A7_calibration", scale=5.0, t_cal=3)
    honest = {"w": torch.ones(D)}
    def ctx(r):
        return AttackContext(round_idx=r, global_state={}, n_clients=N,
                             n_malicious=len(MAL), group_id=0,
                             group_size=len(MAL), rng=np.random.default_rng(0))

    during = attack.craft(honest, ctx(2))
    after = attack.craft(honest, ctx(4))
    assert torch.allclose(during["w"], honest["w"])       # looks honest
    assert not torch.allclose(after["w"], honest["w"])    # then poisons
