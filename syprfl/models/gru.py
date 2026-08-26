"""GRU classifier for IoT-IDS tabular data.

Third architecture for the generalization study (Reviewer 2, comment 6).
The feature vector is read as a short sequence of ``chunk``-sized tokens
and consumed by a bidirectional GRU. Recurrent updates have a markedly
different gradient geometry from feed-forward ones -- weights are shared
across timesteps, so the per-client update concentrates in far fewer
directions -- which is the property worth stressing: if DP-PCC's cohesion
separation held only for MLP-shaped updates, this is where it would
break.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GRUClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        chunk: int = 5,
        hidden: int = 64,
        layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.chunk = max(1, min(chunk, in_dim))
        # pad the feature vector up to a whole number of tokens
        self.pad = (-in_dim) % self.chunk
        self.steps = (in_dim + self.pad) // self.chunk

        self.gru = nn.GRU(self.chunk, hidden, num_layers=layers,
                          batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            x = torch.nn.functional.pad(x, (0, self.pad))
        h, _ = self.gru(x.view(x.shape[0], self.steps, self.chunk))
        return self.head(h[:, -1, :])              # last timestep, both directions

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_gru(in_dim: int, n_classes: int) -> GRUClassifier:
    """Default GRU factory."""
    return GRUClassifier(in_dim=in_dim, n_classes=n_classes)
