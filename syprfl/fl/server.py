"""Federated server: holds global model, aggregates client updates."""
from __future__ import annotations

import torch
import torch.nn as nn


class Server:
    """Coordinates federated rounds and applies aggregated updates.

    The aggregation rule is pluggable: `aggregate_fn` takes a list of
    client deltas (and their sample counts) and returns a single
    aggregated delta. FedAvg is the default. Later stages swap in
    Krum, Median, SyPrFL, etc., without changing this class.
    """

    def __init__(
        self,
        model: nn.Module,
        aggregate_fn,
        global_lr: float = 1.0,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.aggregate_fn = aggregate_fn
        self.global_lr = global_lr

    def get_global_model(self) -> nn.Module:
        return self.model

    def apply_update(self, aggregated_delta: dict[str, torch.Tensor]) -> None:
        """theta <- theta + global_lr * aggregated_delta."""
        new_state = {}
        cur = self.model.state_dict()
        for k in cur:
            new_state[k] = cur[k] + self.global_lr * aggregated_delta[k].to(self.device)
        self.model.load_state_dict(new_state)

    def round(
        self,
        client_deltas: list[dict[str, torch.Tensor]],
        client_weights: list[float],
    ) -> None:
        """Aggregate client deltas and apply to the global model."""
        aggregated = self.aggregate_fn(client_deltas, client_weights)
        self.apply_update(aggregated)


def fedavg_aggregate(
    client_deltas: list[dict[str, torch.Tensor]],
    client_weights: list[float],
) -> dict[str, torch.Tensor]:
    """Weighted average of client deltas (vanilla FedAvg)."""
    total_w = sum(client_weights)
    norm_w = [w / total_w for w in client_weights]

    keys = client_deltas[0].keys()
    agg: dict[str, torch.Tensor] = {}
    for k in keys:
        # integer buffers (e.g. num_batches_tracked) are passed through
        # from the first client rather than averaged into a float, so that
        # every aggregation path produces the same dtypes as the inputs.
        if not client_deltas[0][k].dtype.is_floating_point:
            agg[k] = client_deltas[0][k].clone()
            continue
        stacked = torch.stack([d[k].float() for d in client_deltas], dim=0)
        weights = torch.tensor(norm_w, dtype=torch.float32).view(
            [-1] + [1] * (stacked.dim() - 1)
        )
        agg[k] = (stacked * weights).sum(dim=0)
    return agg
