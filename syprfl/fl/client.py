"""Federated client: holds local data, performs local training."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


class Client:
    """A single federated client.

    Holds a shard of the training data and can run local SGD starting
    from a broadcast global model, returning the resulting update
    delta = (local_model - global_model).
    """

    def __init__(
        self,
        client_id: int,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 64,
        local_epochs: int = 2,
        lr: float = 0.01,
        device: str = "cpu",
    ) -> None:
        self.client_id = client_id
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.lr = lr

        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
        self.n_samples = X.shape[0]

    def local_train(self, global_model: nn.Module,
                    grad_clip: float | None = 1.0) -> dict[str, torch.Tensor]:
        """Run local SGD; return the update delta as a state-dict-like dict.

        Args:
            global_model: the broadcast global model.
            grad_clip: if not None, clip gradients to this max norm before
                the optimizer step (standard in FL for stability). Default 1.0.
        """
        model = copy.deepcopy(global_model).to(self.device)
        model.train()

        # snapshot the starting (global) params
        global_params = {k: v.detach().clone() for k, v in model.state_dict().items()}

        optimizer = torch.optim.SGD(
            model.parameters(), lr=self.lr, momentum=0.9, weight_decay=5e-4
        )
        criterion = nn.CrossEntropyLoss()

        ds = torch.utils.data.TensorDataset(self.X, self.y)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=self.batch_size, shuffle=True, num_workers=0, drop_last=True
        )

        for _ in range(self.local_epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        # delta = local - global
        local_params = model.state_dict()
        delta = {k: (local_params[k] - global_params[k]).detach().cpu()
                 for k in global_params}
        return delta
