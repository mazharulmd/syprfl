"""MLP classifier for IoT-IDS tabular data."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """3-hidden-layer MLP matching Section 8.2 of the paper.

    Architecture: in -> 256 -> 128 -> 64 -> n_classes
    With BatchNorm + ReLU + Dropout(0.2) after each hidden layer.
    Parameter count for d_in=115, n_classes=11: ~92K.
    """

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_classes))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_mlp(in_dim: int, n_classes: int) -> MLP:
    """Default MLP factory."""
    return MLP(in_dim=in_dim, n_classes=n_classes)
