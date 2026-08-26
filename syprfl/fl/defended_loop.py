"""FL loop with both attacks and a pluggable defense aggregator.

Beyond running the round loop, this module now measures the quantities the
analysis section claims (Reviewer 2, comments 10 and 12) instead of
leaving them to be asserted:

* the flagging precision / recall / F1 per round (Section 9.4);
* :math:`\\rho_H` and :math:`\\rho_S` -- the honest and Sybil pairwise
  cohesion of the *actual* projections seen by the detector;
* the empirical value of the left-hand side of the robustness bound,
  Eq. (20), in units of :math:`\\sigma_H`, so the bound can be checked
  round by round;
* the DP budget the run actually spent, via the accountant.

These are returned in the history rows, and the experiment runner writes
them to the results CSV.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from syprfl.analysis.bounds import (
    cohesion_stats,
    detection_metrics,
    empirical_bias_ratio,
    honest_dispersion,
)
from syprfl.attacks.attacks import (
    AttackContext,
    backdoor_asr,
    build_attack,
    poison_client_data,
)
from syprfl.defenses._flatten import delta_to_vector
from syprfl.defenses.dppcc import make_projection
from syprfl.defenses.fltrust import FLTrust
from syprfl.defenses.foolsgold import FoolsGold
from syprfl.defenses.foolsgold_dp import FoolsGoldDP
from syprfl.defenses.peiotds import PEIoTDS
from syprfl.defenses.registry import build_defense
from syprfl.defenses.syprfl_agg import SyPrFL
from syprfl.fl.attacked_loop import assign_sybil_groups
from syprfl.fl.client import Client
from syprfl.fl.server import Server
from syprfl.models import build_model
from syprfl.utils.logging import get_logger
from syprfl.utils.metrics import compute_metrics, predict

logger = get_logger(__name__)


def _build_stateful(defense_name, defense_kwargs, n_clients, n_rounds,
                    local_epochs, local_lr, batch_size, device, root_data):
    """Construct a stateful defense, or return None for stateless ones."""
    kw = dict(defense_kwargs)
    if defense_name == "foolsgold":
        return FoolsGold(n_clients=n_clients, **kw)
    if defense_name in ("foolsgold_dp", "foolsgold_dp_proj"):
        kw.setdefault("mode", "projection" if defense_name.endswith("_proj")
                      else "aggregate")
        kw.setdefault("total_rounds", n_rounds)
        return FoolsGoldDP(n_clients=n_clients, **kw)
    if defense_name == "syprfl":
        kw.setdefault("total_rounds", n_rounds)
        kw.setdefault("n_clients", n_clients)
        return SyPrFL(**kw)
    if defense_name == "peiotds":
        return PEIoTDS(**kw)
    if defense_name == "fltrust":
        if root_data is None:
            raise ValueError("fltrust requires root_data=(X,y)")
        return FLTrust(root_data[0], root_data[1], local_epochs=local_epochs,
                       lr=local_lr, batch_size=batch_size, device=device, **kw)
    return None


def run_defended(
    data, shards,
    defense_name="fedavg", defense_kwargs=None,
    attack_name=None, mal_fraction=0.0, n_groups=1, attack_kwargs=None,
    n_rounds=20, batch_size=64, local_epochs=2, local_lr=0.01,
    global_lr=1.0, device="cpu", eval_every=None, seed=42,
    root_data=None,   # (X, y) for FLTrust
    a6_source=1, a6_target=0, a6_boost=3.0,
    arch="mlp", measure_geometry=True,
):
    defense_kwargs = defense_kwargs or {}
    attack_kwargs = attack_kwargs or {}
    eval_every = eval_every or n_rounds
    n_clients = len(shards)

    # malicious assignment
    if attack_name and mal_fraction > 0:
        group_of, mal_ids = assign_sybil_groups(n_clients, mal_fraction, n_groups, seed)
        attack = build_attack(attack_name, **attack_kwargs)
    else:
        group_of, mal_ids, attack = {}, [], None
    n_mal = len(mal_ids)
    honest_ids = [i for i in range(n_clients) if i not in group_of]

    # bind n_malicious for defenses that need it
    if "n_malicious" not in defense_kwargs and defense_name in ("krum", "multikrum"):
        defense_kwargs["n_malicious"] = max(1, n_mal)

    stateful = _build_stateful(defense_name, defense_kwargs, n_clients,
                               n_rounds, local_epochs, local_lr, batch_size,
                               device, root_data)
    aggregate_fn = None if stateful is not None else build_defense(
        defense_name, **defense_kwargs)

    is_a6 = (attack_name == "A6_backdoor")
    clients = []
    for cid, idx in enumerate(shards):
        cx, cy = data.X_train[idx], data.y_train[idx]
        if is_a6 and cid in group_of:
            cx, cy = poison_client_data(cx, cy, a6_source, a6_target,
                                        frac=0.5, seed=cid)
        clients.append(Client(cid, cx, cy, batch_size, local_epochs,
                              local_lr, device))

    model = build_model(arch, in_dim=data.n_features, n_classes=data.n_classes)
    server = Server(model, aggregate_fn, global_lr=global_lr, device=device)
    Xte = torch.from_numpy(data.X_test).float()
    rng = np.random.default_rng(seed)

    gsizes = {}
    for g in group_of.values():
        gsizes[g] = gsizes.get(g, 0) + 1

    # A4 is projection-aware: hand it the public Pi the detector will use.
    if attack is not None and getattr(attack, "name", "") == "A4_adaptive" \
       and isinstance(stateful, SyPrFL):
        probe = build_model(arch, data.n_features, data.n_classes)
        full_d = delta_to_vector(probe.state_dict()).shape[0]
        stateful.dppcc._ensure_pi(full_d)
        attack.projection = stateful.dppcc.Pi

    # A7 targets the calibration window: give the attacker the window
    # length it is attacking (a public protocol parameter).
    if attack is not None and getattr(attack, "name", "") == "A7_calibration" \
       and isinstance(stateful, SyPrFL):
        attack.t_cal = stateful.dppcc.t_cal

    # a monitor-only projection so detection geometry (rho_H, rho_S) can be
    # reported for defenses that do not compute projections themselves
    monitor_Pi = None

    history = []
    for rnd in range(1, n_rounds + 1):
        t0 = time.time()
        gmodel = server.get_global_model()
        gstate = {k: v.detach().clone() for k, v in gmodel.state_dict().items()}

        _a6_shared = [None]   # holds the round's shared backdoor update
        deltas, weights = [], []
        for client in clients:
            d = client.local_train(gmodel)
            if client.client_id in group_of and attack is not None:
                gid = group_of[client.client_id]
                if is_a6:
                    # coordinated Sybil backdoor: all members submit the SAME
                    # boosted backdoor update (computed once per round), so
                    # their projections cluster and the backdoor dominates.
                    if _a6_shared[0] is None:
                        _a6_shared[0] = {k: (v * a6_boost if v.dtype.is_floating_point
                                             else v.clone())
                                         for k, v in d.items()}
                    d = {k: v.clone() for k, v in _a6_shared[0].items()}
                else:
                    ctx = AttackContext(round_idx=rnd, global_state=gstate,
                                        n_clients=n_clients, n_malicious=n_mal,
                                        group_id=gid, group_size=gsizes[gid], rng=rng)
                    d = attack.craft(d, ctx)
            deltas.append(d)
            weights.append(float(client.n_samples))

        if stateful is not None:
            if defense_name == "fltrust":
                agg = stateful.aggregate(deltas, weights,
                                         global_model=server.get_global_model())
            else:
                agg = stateful.aggregate(deltas, weights)
            server.apply_update(agg)
        else:
            agg = aggregate_fn(deltas, weights)
            server.apply_update(agg)

        is_eval = (rnd % eval_every == 0 or rnd == n_rounds)
        diag = _round_diagnostics(stateful, deltas, weights, agg, mal_ids,
                                  honest_ids, n_clients)
        if diag.get("rho_H") is None and measure_geometry and is_eval:
            # No detector-side projections here, so measure the same
            # geometry on a monitor projection: rho_H is then comparable
            # across every defense in the grid, not just SyPrFL. Only on
            # eval rounds, since the projection is O(n k d).
            if monitor_Pi is None and len(honest_ids) > 1:
                monitor_Pi = make_projection(
                    delta_to_vector(deltas[0]).shape[0], 64, seed)
            diag.update(_monitor_geometry(monitor_Pi, deltas, mal_ids, honest_ids))

        if is_eval:
            y_pred = predict(server.get_global_model(), Xte, 512, device)
            m = compute_metrics(data.y_test, y_pred)
            if is_a6:
                m["asr"] = backdoor_asr(server.get_global_model(),
                                        data.X_test, data.y_test,
                                        a6_source, a6_target, device)
            logger.info("  [%s vs %s] Round %3d/%d | acc=%.4f f1=%.4f | %.1fs",
                        defense_name, attack_name or "clean", rnd, n_rounds,
                        m["accuracy"], m["f1_macro"], time.time() - t0)
            history.append({"round": rnd, **m, **diag,
                            "round_time_s": time.time() - t0})
        else:
            history.append({"round": rnd, **diag,
                            "round_time_s": time.time() - t0})

    privacy = getattr(stateful, "privacy", None)
    if privacy is not None:
        logger.info("  privacy budget: %s", privacy.summary())
        history[-1]["privacy"] = privacy
    for row in history:
        row["arch"] = arch
    return history


def _aggregate_vector(agg, reference):
    """Flatten an aggregate to match ``delta_to_vector(reference)``.

    Some aggregation rules float-cast integer buffers on the way out, so
    the aggregate is filtered against the reference delta's dtypes before
    being compared with stacked client updates.
    """
    return delta_to_vector({k: v for k, v in agg.items()
                            if reference[k].dtype.is_floating_point})


def _round_diagnostics(stateful, deltas, weights, agg, mal_ids, honest_ids,
                       n_clients):
    """Detection quality, cohesion geometry, and the Eq. (20) LHS."""
    out: dict = {}
    agg_vec = _aggregate_vector(agg, deltas[0])
    trust = getattr(stateful, "last_weights", None)
    flagged = getattr(stateful, "last_flagged", None)

    if flagged is not None:
        out.update(detection_metrics(flagged, mal_ids, n_clients))
        out["n_flagged"] = len(flagged)

    if trust:
        combined = [trust[i] * weights[i] for i in range(len(deltas))]
        out["bias_ratio"] = empirical_bias_ratio(
            deltas, combined, honest_ids, aggregate=agg_vec)
        out["mal_weight_mass"] = (
            sum(combined[i] for i in mal_ids) / sum(combined)
            if mal_ids and sum(combined) > 0 else 0.0)
    else:
        out["bias_ratio"] = empirical_bias_ratio(
            deltas, weights, honest_ids, aggregate=agg_vec)
        out["mal_weight_mass"] = (
            sum(weights[i] for i in mal_ids) / sum(weights) if mal_ids else 0.0)
    out["sigma_H"] = honest_dispersion(deltas, honest_ids)

    info = getattr(stateful, "last_info", None) or {}
    P = info.get("projections")
    out["tau"] = info.get("tau")
    out["threshold"] = info.get("threshold")
    out["calibrating"] = info.get("calibrating")
    if P is not None:
        out["rho_H"] = cohesion_stats(P, honest_ids)["mean"] if honest_ids else None
        out["rho_S"] = cohesion_stats(P, mal_ids)["mean"] if len(mal_ids) > 1 else None
    else:
        out["rho_H"] = None
        out["rho_S"] = None
    return out


def _monitor_geometry(Pi, deltas, mal_ids, honest_ids):
    """rho_H / rho_S under a monitor projection (no DP noise, no clipping).

    Used only for reporting, and only for defenses whose own aggregation
    path does not build projections, so that the honest heterogeneity
    floor can be compared across every defense in the grid.
    """
    if Pi is None:
        return {"rho_H": None, "rho_S": None}
    P = np.stack([(Pi @ delta_to_vector(d)).numpy() for d in deltas])
    return {
        "rho_H": cohesion_stats(P, honest_ids)["mean"] if len(honest_ids) > 1 else None,
        "rho_S": cohesion_stats(P, mal_ids)["mean"] if len(mal_ids) > 1 else None,
    }
