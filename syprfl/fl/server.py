"""Federated server: holds global model, aggregates client updates."""
from __future__ import annotations

import copy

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

    def apply_update(self, aggregated_delta: dict[str, torch.Tensor],
                     clip: float | None = 1.0) -> None:
        """theta <- theta + global_lr * aggregated_delta.

        Args:
            aggregated_delta: the aggregated update from the defense.
            clip: if not None, clip the global update to this max norm
                before applying (standard in FL for stability). Default 1.0.
        """
        # flatten to clip the full update vector
        if clip is not None:
            import torch
            vec = torch.cat([v.flatten().float() for v in aggregated_delta.values()])
            nrm = vec.norm()
            if nrm > clip:
                aggregated_delta = {
                    k: v * (clip / nrm) for k, v in aggregated_delta.items()
                }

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
        stacked = torch.stack([d[k].float() for d in client_deltas], dim=0)
        weights = torch.tensor(norm_w, dtype=torch.float32).view(
            [-1] + [1] * (stacked.dim() - 1)
        )
        agg[k] = (stacked * weights).sum(dim=0)
    return agg
