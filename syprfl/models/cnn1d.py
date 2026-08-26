"""1-D CNN classifier for IoT-IDS tabular data.

Second architecture for the generalization study (Reviewer 2, comment 6).
The feature vector is treated as a length-``in_dim`` signal with one
channel, so a stack of 1-D convolutions can pick up local structure among
adjacent engineered features -- a genuinely different inductive bias from
the MLP's fully-connected mixing, which matters here because the point of
the study is whether SyPrFL's detection behaviour depends on the update
geometry a particular architecture produces.

Architecture: Conv(1->32,k5) -> Conv(32->64,k3) -> Conv(64->64,k3), each
with BatchNorm + ReLU and max-pooling after the first two blocks, then
global average pooling and a linear head. At ``in_dim=115``,
``n_classes=11`` this is roughly 30K parameters -- deliberately a
different order from the MLP's ~92K, so that ``d`` changes too.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        channels: tuple[int, ...] = (32, 64, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim

        blocks: list[nn.Module] = []
        prev, length = 1, in_dim
        for bi, ch in enumerate(channels):
            kernel = 5 if bi == 0 else 3
            padding = kernel // 2
            blocks += [
                nn.Conv1d(prev, ch, kernel_size=kernel, padding=padding),
                nn.BatchNorm1d(ch),
                nn.ReLU(inplace=True),
            ]
            # pool while the signal is still long enough to halve
            if bi < len(channels) - 1 and length >= 4:
                blocks.append(nn.MaxPool1d(2))
                length //= 2
            prev = ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(prev, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x.unsqueeze(1))          # (B, 1, in_dim)
        h = self.pool(h).squeeze(-1)               # (B, C)
        return self.head(h)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_cnn1d(in_dim: int, n_classes: int) -> CNN1D:
    """Default 1-D CNN factory."""
    return CNN1D(in_dim=in_dim, n_classes=n_classes)
