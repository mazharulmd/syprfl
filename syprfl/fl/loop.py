"""Federated training loop tying clients and server together."""
from __future__ import annotations

import time

import numpy as np
import torch

from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate
from syprfl.models.mlp import build_mlp
from syprfl.utils.logging import get_logger
from syprfl.utils.metrics import compute_metrics, predict

logger = get_logger(__name__)


def build_clients(data, shards, batch_size, local_epochs, lr, device):
    """Construct one Client per shard."""
    clients = []
    for cid, idx in enumerate(shards):
        clients.append(Client(
            client_id=cid,
            X=data.X_train[idx],
            y=data.y_train[idx],
            batch_size=batch_size,
            local_epochs=local_epochs,
            lr=lr,
            device=device,
        ))
    return clients


def run_fedavg(
    data,
    shards,
    n_rounds: int = 30,
    batch_size: int = 64,
    local_epochs: int = 2,
    local_lr: float = 0.01,
    global_lr: float = 1.0,
    device: str = "cpu",
    eval_every: int = 1,
) -> list[dict]:
    """Run vanilla FedAvg and return per-round metric history."""
    clients = build_clients(data, shards, batch_size, local_epochs, local_lr, device)
    logger.info("Built %d clients", len(clients))

    model = build_mlp(in_dim=data.n_features, n_classes=data.n_classes)
    server = Server(model=model, aggregate_fn=fedavg_aggregate,
                    global_lr=global_lr, device=device)

    Xte = torch.from_numpy(data.X_test).float()

    history = []
    for rnd in range(1, n_rounds + 1):
        t0 = time.time()
        global_model = server.get_global_model()

        deltas, weights = [], []
        for client in clients:
            delta = client.local_train(global_model)
            deltas.append(delta)
            weights.append(float(client.n_samples))

        server.round(deltas, weights)

        if rnd % eval_every == 0 or rnd == n_rounds:
            y_pred = predict(server.get_global_model(), Xte,
                             batch_size=512, device=device)
            m = compute_metrics(data.y_test, y_pred)
            dt = time.time() - t0
            logger.info(
                "Round %3d/%d | acc=%.4f | f1_macro=%.4f | %.1fs",
                rnd, n_rounds, m["accuracy"], m["f1_macro"], dt,
            )
            history.append({"round": rnd, **m})

    return history
