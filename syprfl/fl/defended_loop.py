"""FL loop with both attacks and a pluggable defense aggregator."""
from __future__ import annotations

import time

import numpy as np
import torch

from syprfl.attacks.attacks import (AttackContext, build_attack,
    poison_client_data, backdoor_asr)
from syprfl.fl.attacked_loop import assign_sybil_groups
from syprfl.fl.client import Client
from syprfl.fl.server import Server
from syprfl.defenses.registry import build_defense
from syprfl.defenses.foolsgold import FoolsGold
from syprfl.defenses.fltrust import FLTrust
from syprfl.defenses.peiotds import PEIoTDS
from syprfl.defenses.syprfl_agg import SyPrFL
from syprfl.defenses.syprfl_agg import SyPrFL
from syprfl.models.mlp import build_mlp
from syprfl.utils.logging import get_logger
from syprfl.utils.metrics import compute_metrics, predict

logger = get_logger(__name__)


def run_defended(
    data, shards,
    defense_name="fedavg", defense_kwargs=None,
    attack_name=None, mal_fraction=0.0, n_groups=1, attack_kwargs=None,
    n_rounds=20, batch_size=64, local_epochs=2, local_lr=0.01,
    global_lr=1.0, device="cpu", eval_every=None, seed=42,
    root_data=None,   # (X, y) for FLTrust
    a6_source=1, a6_target=0, a6_boost=3.0,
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

    # bind n_malicious for defenses that need it
    if "n_malicious" not in defense_kwargs and defense_name in ("krum", "multikrum"):
        defense_kwargs["n_malicious"] = max(1, n_mal)

    # stateful defenses handled specially (not via stateless registry)
    stateful = None
    if defense_name == "foolsgold":
        stateful = FoolsGold(n_clients=n_clients)
        aggregate_fn = None
    elif defense_name == "syprfl":
        stateful = SyPrFL(**defense_kwargs)
        aggregate_fn = None
    elif defense_name == "syprfl":
        stateful = SyPrFL(**defense_kwargs)
        aggregate_fn = None
    elif defense_name == "peiotds":
        stateful = PEIoTDS(**defense_kwargs)
        aggregate_fn = None
    elif defense_name == "fltrust":
        if root_data is None:
            raise ValueError("fltrust requires root_data=(X,y)")
        stateful = FLTrust(root_data[0], root_data[1],
                           local_epochs=local_epochs, lr=local_lr,
                           batch_size=batch_size, device=device)
        aggregate_fn = None
    else:
        aggregate_fn = build_defense(defense_name, **defense_kwargs)

    is_a6 = (attack_name == "A6_backdoor")
    clients = []
    for cid, idx in enumerate(shards):
        cx, cy = data.X_train[idx], data.y_train[idx]
        if is_a6 and cid in group_of:
            cx, cy = poison_client_data(cx, cy, a6_source, a6_target,
                                        frac=0.5, seed=cid)
        clients.append(Client(cid, cx, cy, batch_size, local_epochs,
                              local_lr, device))

    model = build_mlp(in_dim=data.n_features, n_classes=data.n_classes)
    server = Server(model, aggregate_fn, global_lr=global_lr, device=device)
    Xte = torch.from_numpy(data.X_test).float()
    rng = np.random.default_rng(seed)

    gsizes = {}
    for g in group_of.values():
        gsizes[g] = gsizes.get(g, 0) + 1

    # give projection-aware attacks access to Pi when SyPrFL is active
    if attack is not None and getattr(attack, "name", "") == "A4_adaptive" \
       and stateful is not None and defense_name == "syprfl":
        # ensure Pi exists, then hand it to the attacker
        d_dim = data.X_train.shape[1]
        _ = stateful.dppcc  # DPPCC builds Pi lazily on first detect; force now
        from syprfl.defenses.dppcc import make_projection
        from syprfl.models.mlp import build_mlp as _bm
        _probe = _bm(data.n_features, data.n_classes)
        from syprfl.defenses._flatten import delta_to_vector as _d2v
        full_d = _d2v({k: v for k, v in _probe.state_dict().items()}).shape[0]
        stateful.dppcc._ensure_pi(full_d)
        attack.projection = stateful.dppcc.Pi

    # give projection-aware attacks access to Pi when SyPrFL is active
    if attack is not None and getattr(attack, "name", "") == "A4_adaptive" \
       and stateful is not None and defense_name == "syprfl":
        # ensure Pi exists, then hand it to the attacker
        d_dim = data.X_train.shape[1]
        _ = stateful.dppcc  # DPPCC builds Pi lazily on first detect; force now
        from syprfl.defenses.dppcc import make_projection
        from syprfl.models.mlp import build_mlp as _bm
        _probe = _bm(data.n_features, data.n_classes)
        from syprfl.defenses._flatten import delta_to_vector as _d2v
        full_d = _d2v({k: v for k, v in _probe.state_dict().items()}).shape[0]
        stateful.dppcc._ensure_pi(full_d)
        attack.projection = stateful.dppcc.Pi

    # give projection-aware attacks access to Pi when SyPrFL is active
    if attack is not None and getattr(attack, "name", "") == "A4_adaptive" \
       and stateful is not None and defense_name == "syprfl":
        # ensure Pi exists, then hand it to the attacker
        d_dim = data.X_train.shape[1]
        _ = stateful.dppcc  # DPPCC builds Pi lazily on first detect; force now
        from syprfl.defenses.dppcc import make_projection
        from syprfl.models.mlp import build_mlp as _bm
        _probe = _bm(data.n_features, data.n_classes)
        from syprfl.defenses._flatten import delta_to_vector as _d2v
        full_d = _d2v({k: v for k, v in _probe.state_dict().items()}).shape[0]
        stateful.dppcc._ensure_pi(full_d)
        attack.projection = stateful.dppcc.Pi

    history = []
    for rnd in range(1, n_rounds + 1):
        t0 = time.time()
        gmodel = server.get_global_model()
        gstate = {k: v.detach().clone() for k, v in gmodel.state_dict().items()}

        _a6_shared = [None]   # holds the round\'s shared backdoor update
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
            server.round(deltas, weights)

        if rnd % eval_every == 0 or rnd == n_rounds:
            y_pred = predict(server.get_global_model(), Xte, 512, device)
            m = compute_metrics(data.y_test, y_pred)
            if is_a6:
                m["asr"] = backdoor_asr(server.get_global_model(),
                                        data.X_test, data.y_test,
                                        a6_source, a6_target, device)
            logger.info("  [%s vs %s] Round %3d/%d | acc=%.4f f1=%.4f | %.1fs",
                        defense_name, attack_name or "clean", rnd, n_rounds,
                        m["accuracy"], m["f1_macro"], time.time() - t0)
            history.append({"round": rnd, **m})

    return history
