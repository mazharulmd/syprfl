"""Registry of defenses and a defended FL loop runner."""
from __future__ import annotations

import functools
import time

import torch

from syprfl.defenses.robust import (
    krum_aggregate, multi_krum_aggregate,
    median_aggregate, trimmed_mean_aggregate,
)
from syprfl.fl.server import fedavg_aggregate
from syprfl.defenses.secagg import secagg_aggregate
from syprfl.defenses.dp_fedavg import dp_fedavg_aggregate
import functools as _ft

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

def _build_secagg(**kw):
    return secagg_aggregate

def _build_dpfedavg(clip_C=1.0, noise_sigma=1.0, **kw):
    return functools.partial(dp_fedavg_aggregate, clip_C=clip_C, noise_sigma=noise_sigma)


def _build_stateful_placeholder(**kw):
    raise RuntimeError("stateful defense handled in defended_loop, not registry")

DEFENSE_BUILDERS = {
    "fedavg": _build_fedavg,
    "krum": _build_krum,
    "multikrum": _build_multikrum,
    "median": _build_median,
    "trimmed_mean": _build_trimmed,
    "secagg": _build_secagg,
    "dp_fedavg": _build_dpfedavg,
    "foolsgold": _build_stateful_placeholder,
    "fltrust": _build_stateful_placeholder,
    "peiotds": _build_stateful_placeholder,
    "syprfl": _build_stateful_placeholder,
    "syprfl": _build_stateful_placeholder,
}


def build_defense(name, **kwargs):
    if name not in DEFENSE_BUILDERS:
        raise ValueError(f"Unknown defense {name}. Choose {list(DEFENSE_BUILDERS)}")
    return DEFENSE_BUILDERS[name](**kwargs)
