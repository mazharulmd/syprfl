"""Federated loop with attackers (Sybil groups) for Stage 5+."""
from __future__ import annotations

import time

import numpy as np
import torch

from syprfl.attacks.attacks import AttackContext, build_attack
from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate
from syprfl.models.mlp import build_mlp
from syprfl.utils.logging import get_logger
from syprfl.utils.metrics import compute_metrics, predict

logger = get_logger(__name__)


def assign_sybil_groups(n_clients, mal_fraction, n_groups, seed=42):
    """Pick malicious client ids and assign them to groups.

    Returns: dict client_id -> group_id (only for malicious clients).
    Honest clients are absent from the dict.
    """
    rng = np.random.default_rng(seed)
    n_mal = int(round(mal_fraction * n_clients))
    mal_ids = sorted(rng.choice(n_clients, size=n_mal, replace=False).tolist())
    assignment = {}
    for i, cid in enumerate(mal_ids):
        assignment[cid] = i % n_groups
    return assignment, mal_ids


def run_fedavg_attacked(
    data,
    shards,
    attack_name: str,
    mal_fraction: float = 0.3,
    n_groups: int = 1,
    n_rounds: int = 30,
    batch_size: int = 64,
    local_epochs: int = 2,
    local_lr: float = 0.01,
    global_lr: float = 1.0,
    device: str = "cpu",
    eval_every: int = 1,
    attack_kwargs: dict | None = None,
    seed: int = 42,
) -> list[dict]:
    """FedAvg with a fraction of clients acting as coordinated Sybils."""
    attack_kwargs = attack_kwargs or {}
    n_clients = len(shards)

    group_of, mal_ids = assign_sybil_groups(n_clients, mal_fraction, n_groups, seed)
    n_mal = len(mal_ids)
    group_sizes = {}
    for g in group_of.values():
        group_sizes[g] = group_sizes.get(g, 0) + 1
    logger.info("Attack=%s | %d/%d malicious in %d group(s): %s",
                attack_name, n_mal, n_clients, n_groups, group_of)

    clients = []
    for cid, idx in enumerate(shards):
        clients.append(Client(cid, data.X_train[idx], data.y_train[idx],
                              batch_size, local_epochs, local_lr, device))

    attack = build_attack(attack_name, **attack_kwargs)

    model = build_mlp(in_dim=data.n_features, n_classes=data.n_classes)
    server = Server(model, fedavg_aggregate, global_lr=global_lr, device=device)
    Xte = torch.from_numpy(data.X_test).float()
    rng = np.random.default_rng(seed)

    history = []
    for rnd in range(1, n_rounds + 1):
        t0 = time.time()
        gmodel = server.get_global_model()
        gstate = {k: v.detach().clone() for k, v in gmodel.state_dict().items()}

        deltas, weights = [], []
        for client in clients:
            honest_delta = client.local_train(gmodel, grad_clip=1.0)
            if client.client_id in group_of:
                gid = group_of[client.client_id]
                ctx = AttackContext(
                    round_idx=rnd, global_state=gstate,
                    n_clients=n_clients, n_malicious=n_mal,
                    group_id=gid, group_size=group_sizes[gid],
                    rng=rng,
                )
                delta = attack.craft(honest_delta, ctx)
            else:
                delta = honest_delta
            deltas.append(delta)
            weights.append(float(client.n_samples))

        server.round(deltas, weights)

        if rnd % eval_every == 0 or rnd == n_rounds:
            y_pred = predict(server.get_global_model(), Xte, 512, device)
            m = compute_metrics(data.y_test, y_pred)
            logger.info("Round %3d/%d | acc=%.4f | f1_macro=%.4f | %.1fs",
                        rnd, n_rounds, m["accuracy"], m["f1_macro"], time.time() - t0)
            history.append({"round": rnd, **m})

    return history
