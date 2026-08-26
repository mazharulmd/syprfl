"""End-to-end checks of the defended loop on the synthetic backend.

These run offline (no dataset download) and are deliberately short: they
check that every defense in the registry completes a round, that the
results carry the diagnostics the paper reports, and that SyPrFL's
detection actually fires against a coordinated group.
"""
from __future__ import annotations

import numpy as np
import pytest

from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.defenses.registry import DEFENSE_BUILDERS, capabilities
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.seeding import set_seed

SYPRFL_KW = {"k": 16, "clip_C": 50.0, "agg_clip_C": 15.0, "noise_sigma": 0.5,
             "gamma": 1.5, "t_cal": 2, "records_per_client": 200}


@pytest.fixture(scope="module")
def data():
    return prepare_dataset("synthetic", subsample_per_class=150, seed=42)


@pytest.fixture(scope="module")
def shards(data):
    return partition_dirichlet(data.y_train, 10, alpha=0.5, seed=42)


def _run(data, shards, defense, attack="A1_consistent", rounds=6, **kw):
    set_seed(42)
    root = None
    if defense == "fltrust":
        root = (data.X_train[:100], data.y_train[:100])
    return run_defended(
        data, shards, defense_name=defense,
        defense_kwargs=kw.pop("defense_kwargs", {}),
        attack_name=attack, mal_fraction=0.3,
        attack_kwargs={"scale": 5.0} if attack else {},
        n_rounds=rounds, seed=42, eval_every=rounds, root_data=root, **kw)


@pytest.mark.parametrize("defense", sorted(DEFENSE_BUILDERS))
def test_every_defense_completes_a_run(data, shards, defense):
    kw = {"defense_kwargs": dict(SYPRFL_KW)} if defense == "syprfl" else {}
    hist = _run(data, shards, defense, rounds=3, **kw)
    assert len(hist) == 3
    assert 0.0 <= hist[-1]["accuracy"] <= 1.0
    assert hist[-1]["bias_ratio"] is not None


@pytest.mark.parametrize("arch", ["mlp", "cnn1d", "gru"])
def test_syprfl_runs_on_every_architecture(data, shards, arch):
    hist = _run(data, shards, "syprfl", rounds=4, arch=arch,
                defense_kwargs=dict(SYPRFL_KW))
    assert hist[-1]["arch"] == arch
    assert 0.0 <= hist[-1]["accuracy"] <= 1.0


def test_syprfl_detects_a_coordinated_group(data, shards):
    hist = _run(data, shards, "syprfl", rounds=8,
                defense_kwargs=dict(SYPRFL_KW))
    post = [r for r in hist if r.get("calibrating") is False]
    assert post, "flagging never activated"
    assert max(r["det_recall"] for r in post) > 0.5


def test_syprfl_suppresses_malicious_weight_mass(data, shards):
    attacked = _run(data, shards, "syprfl", rounds=8,
                    defense_kwargs=dict(SYPRFL_KW))
    undefended = _run(data, shards, "fedavg", rounds=8)
    assert attacked[-1]["mal_weight_mass"] < undefended[-1]["mal_weight_mass"]


def test_clean_run_flags_nobody(data, shards):
    hist = _run(data, shards, "syprfl", attack=None, rounds=8,
                defense_kwargs=dict(SYPRFL_KW))
    post = [r for r in hist if r.get("calibrating") is False]
    assert all(r["n_flagged"] == 0 for r in post)


def test_calibration_window_is_reported(data, shards):
    hist = _run(data, shards, "syprfl", rounds=6,
                defense_kwargs=dict(SYPRFL_KW))
    assert [r["calibrating"] for r in hist[:2]] == [True, True]
    assert hist[-1]["calibrating"] is False


def test_privacy_budget_is_attached_to_dp_runs(data, shards):
    hist = _run(data, shards, "syprfl", rounds=3,
                defense_kwargs=dict(SYPRFL_KW))
    budget = hist[-1].get("privacy")
    assert budget is not None
    assert budget.epsilon_total > 0
    assert budget.as_row()["dp_unit"] == "record"


def test_geometry_is_measured_for_non_projection_defenses(data, shards):
    hist = _run(data, shards, "fedavg", rounds=3)
    assert hist[-1]["rho_H"] is not None
    assert hist[-1]["rho_S"] is not None


def test_capability_table_covers_every_registered_defense():
    for name in DEFENSE_BUILDERS:
        cap = capabilities(name)
        assert set(cap) == {"hides_updates", "dp", "sybil_aware"}


def test_only_syprfl_family_claims_all_three_capabilities():
    from syprfl.defenses.registry import DEFENSE_CAPABILITIES
    full = {d for d, c in DEFENSE_CAPABILITIES.items() if all(c.values())}
    assert full == {"syprfl", "foolsgold_dp_proj"}


def test_a7_degrades_detection_relative_to_a1(data, shards):
    """The calibration window is a real attack surface, not a formality."""
    a1 = _run(data, shards, "syprfl", attack="A1_consistent", rounds=10,
              defense_kwargs=dict(SYPRFL_KW))
    a7 = _run(data, shards, "syprfl", attack="A7_calibration", rounds=10,
              defense_kwargs=dict(SYPRFL_KW))

    def mean_f1(hist):
        post = [r["det_f1"] for r in hist if r.get("calibrating") is False]
        return float(np.mean(post)) if post else 0.0

    assert mean_f1(a7) <= mean_f1(a1)
