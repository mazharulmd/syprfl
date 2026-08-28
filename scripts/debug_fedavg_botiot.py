import torch
from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet
from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate
from syprfl.models.mlp import build_mlp
from syprfl.utils.seeding import set_seed

set_seed(1)
d = prepare_dataset("botiot", subsample_per_class=2000, seed=1)
sh = partition_dirichlet(d.y_train, 10, alpha=0.5, seed=1)

model = build_mlp(in_dim=d.n_features, n_classes=d.n_classes)
clients = [Client(cid, d.X_train[idx], d.y_train[idx], 64, 2, 0.01, "cpu") for cid, idx in enumerate(sh)]
server = Server(model, fedavg_aggregate, global_lr=1.0, device="cpu")

for rnd in range(1, 12):
    gmodel = server.get_global_model()
    deltas = [c.local_train(gmodel) for c in clients]
    server.round(deltas, [float(c.n_samples) for c in clients])
    gm_state = server.get_global_model().state_dict()
    bad = any(torch.isinf(v).any() or torch.isnan(v).any() for v in gm_state.values())
    print(f"R{rnd}: global model {'exploded' if bad else 'ok'}")
    if bad:
        break
