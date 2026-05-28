"""FLTrust (Cao et al. 2021).

The server holds a small trusted root dataset. Each round it computes its
own reference update g0 by training on the root data, then weights every
client i by ReLU(cos(g_i, g0)) and normalizes client updates to g0's
magnitude before averaging.

Stateful: holds the root dataset and trains a copy of the global model on
it each round.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from syprfl.defenses._flatten import delta_to_vector, stack_deltas, vector_to_delta


class FLTrust:
    def __init__(self, root_X, root_y, local_epochs=2, lr=0.01,
                 batch_size=64, device="cpu", epsilon=1e-8):
        self.root_X = torch.from_numpy(root_X).float()
        self.root_y = torch.from_numpy(root_y).long()
        self.local_epochs = local_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.epsilon = epsilon

    def _server_update(self, global_model):
        """Train a copy of the global model on the root set -> reference delta."""
        model = copy.deepcopy(global_model).to(self.device)
        model.train()
        g0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
        opt = torch.optim.SGD(model.parameters(), lr=self.lr, momentum=0.9)
        crit = nn.CrossEntropyLoss()
        ds = torch.utils.data.TensorDataset(self.root_X, self.root_y)
        loader = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        for _ in range(self.local_epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
        local = model.state_dict()
        return {k: (local[k] - g0[k]).detach().cpu() for k in g0}

    def aggregate(self, client_deltas, client_weights, global_model=None):
        if global_model is None:
            raise ValueError("FLTrust needs the current global_model")
        ref = self._server_update(global_model)
        ref_vec = delta_to_vector(ref)
        ref_norm = ref_vec.norm() + self.epsilon

        M = stack_deltas(client_deltas)             # (n x d)
        trust = []
        for i in range(M.shape[0]):
            ci = M[i]
            cos = torch.dot(ci, ref_vec) / (ci.norm() * ref_norm + self.epsilon)
            ts = torch.relu(cos)                      # ReLU-clipped trust
            trust.append(ts)
        trust = torch.stack(trust)

        if trust.sum() <= self.epsilon:
            # all clients rejected -> fall back to reference update
            return vector_to_delta(ref_vec, client_deltas[0])

        # normalize each client to reference magnitude, weight by trust
        agg = torch.zeros_like(ref_vec)
        for i in range(M.shape[0]):
            ci = M[i]
            normed = ci / (ci.norm() + self.epsilon) * ref_norm
            agg += trust[i] * normed
        agg = agg / (trust.sum() + self.epsilon)
        return vector_to_delta(agg, client_deltas[0])
