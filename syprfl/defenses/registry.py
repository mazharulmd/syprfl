"""Registry of defenses.

Stateless rules are built here; stateful ones (which carry history, a
baseline, or a root dataset across rounds) are constructed by
:mod:`syprfl.fl.defended_loop` through :data:`STATEFUL_DEFENSES`.
"""
from __future__ import annotations

import functools

from syprfl.defenses.dp_fedavg import dp_fedavg_aggregate
from syprfl.defenses.robust import (
    krum_aggregate,
    median_aggregate,
    multi_krum_aggregate,
    trimmed_mean_aggregate,
)
from syprfl.defenses.secagg import secagg_aggregate
from syprfl.fl.server import fedavg_aggregate


# name -> builder(**kwargs) -> aggregate_fn(deltas, weights)
def _build_fedavg(**kw):
    return fedavg_aggregate


def _build_krum(n_malicious=None, **kw):
    return functools.partial(krum_aggregate, n_malicious=n_malicious)


def _build_multikrum(n_malicious=None, m=None, **kw):
    return functools.partial(multi_krum_aggregate, n_malicious=n_malicious, m=m)


def _build_median(**kw):
    return median_aggregate


def _build_trimmed(beta=0.2, **kw):
    return functools.partial(trimmed_mean_aggregate, beta=beta)


def _build_secagg(mode="ideal", **kw):
    return functools.partial(secagg_aggregate, mode=mode)


def _build_dpfedavg(clip_C=15.0, noise_sigma=1.0, **kw):
    return functools.partial(dp_fedavg_aggregate, clip_C=clip_C,
                             noise_sigma=noise_sigma)


# Defenses that keep state across rounds. The loop instantiates these.
STATEFUL_DEFENSES = ("foolsgold", "foolsgold_dp", "foolsgold_dp_proj",
                     "fltrust", "peiotds", "syprfl")


def _build_stateful_placeholder(name):
    def _raise(**kw):
        raise RuntimeError(
            f"'{name}' is stateful and is constructed in defended_loop, "
            "not through the registry")
    return _raise


DEFENSE_BUILDERS = {
    "fedavg": _build_fedavg,
    "krum": _build_krum,
    "multikrum": _build_multikrum,
    "median": _build_median,
    "trimmed_mean": _build_trimmed,
    "secagg": _build_secagg,
    "dp_fedavg": _build_dpfedavg,
    **{name: _build_stateful_placeholder(name) for name in STATEFUL_DEFENSES},
}

# What each defense actually provides. The paper's central claim is that
# one row -- and only one -- has all three columns set, so the claim is
# stated here, next to the implementations, and the comparison table is
# generated from it (scripts/make_tables.py --capabilities) instead of
# being maintained by hand.
#
#   hides_updates : the server never sees an individual client update
#                   (mask-based secure aggregation). DP on the *output*
#                   does not count: it leaves the inputs in the clear.
#   dp            : a formal (eps, delta) guarantee on what the server
#                   learns, with a budget the accountant can report.
#   sybil_aware   : uses relational structure across clients to suppress
#                   coordinated groups, as opposed to per-update outlier
#                   filtering (which coordinated Sybils defeat by
#                   construction, since a colluding majority *is* the
#                   consensus).
DEFENSE_CAPABILITIES = {
    "fedavg":            {"hides_updates": False, "dp": False, "sybil_aware": False},
    "krum":              {"hides_updates": False, "dp": False, "sybil_aware": False},
    "multikrum":         {"hides_updates": False, "dp": False, "sybil_aware": False},
    "median":            {"hides_updates": False, "dp": False, "sybil_aware": False},
    "trimmed_mean":      {"hides_updates": False, "dp": False, "sybil_aware": False},
    "fltrust":           {"hides_updates": False, "dp": False, "sybil_aware": False},
    "foolsgold":         {"hides_updates": False, "dp": False, "sybil_aware": True},
    "secagg":            {"hides_updates": True,  "dp": False, "sybil_aware": False},
    "dp_fedavg":         {"hides_updates": False, "dp": True,  "sybil_aware": False},
    "peiotds":           {"hides_updates": False, "dp": True,  "sybil_aware": False},
    "foolsgold_dp":      {"hides_updates": False, "dp": True,  "sybil_aware": True},
    "foolsgold_dp_proj": {"hides_updates": True,  "dp": True,  "sybil_aware": True},
    "syprfl":            {"hides_updates": True,  "dp": True,  "sybil_aware": True},
}


def capabilities(name: str) -> dict:
    """Capability row for a defense (see :data:`DEFENSE_CAPABILITIES`)."""
    return DEFENSE_CAPABILITIES.get(
        name, {"hides_updates": False, "dp": False, "sybil_aware": False})


def build_defense(name, **kwargs):
    if name not in DEFENSE_BUILDERS:
        raise ValueError(f"Unknown defense {name}. Choose {list(DEFENSE_BUILDERS)}")
    return DEFENSE_BUILDERS[name](**kwargs)
