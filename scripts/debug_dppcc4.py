import traceback
import numpy as np
import torch
from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet
from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate
from syprfl.models.mlp import build_mlp
from syprfl.utils.seeding import set_seed
from syprfl.attacks.attacks import build_attack, AttackContext
from syprfl.fl.attacked_loop import assign_sybil_groups
from syprfl.defenses.dppcc import DPPCC
from syprfl.defenses._flatten import delta_to_vector

set_seed(1)
d = prepare_dataset("botiot", subsample_per_class=2000, seed=1)
sh = partition_dirichlet(d.y_train, 10, alpha=0.5, seed=1)

group_of, mal_ids = assign_sybil_groups(10, 0.3, 3, 1)
attack = build_attack("A2_multigroup", scale=5.0)

model = build_mlp(in_dim=d.n_features, n_classes=d.n_classes)
clients = [Client(cid, d.X_train[idx], d.y_train[idx], 64, 2, 0.01, "cpu") for cid, idx in enumerate(sh)]
server = Server(model, fedavg_aggregate, global_lr=1.0, device="cpu")

dp = DPPCC(k=64, clip_C=50.0, noise_sigma=0.5, gamma=1.5)
rng = np.random.default_rng(1)

for rnd in range(1, 10):
    gmodel = server.get_global_model()
    gstate = {k: v.detach().clone() for k, v in gmodel.state_dict().items()}
    deltas, weights = [], []
    for client in clients:
        d_local = client.local_train(gmodel)
        if client.client_id in group_of:
            gid = group_of[client.client_id]
            ctx = AttackContext(round_idx=rnd, global_state=gstate, n_clients=10,
                                n_malicious=len(mal_ids), group_id=gid, group_size=1, rng=rng)
            d_local = attack.craft(d_local, ctx)
        deltas.append(d_local)
        weights.append(float(client.n_samples))

    # Debug: check honest vs malicious deltas
    for i, delta in enumerate(deltas):
        v = delta_to_vector(delta)
        is_mal = i in group_of
        print(f"  R{rnd} client {i} ({'mal' if is_mal else 'hon'}): norm={v.norm():.4f} max={v.max():.4f}")

    server.round(deltas, weights)
    # check global model state
    gm_state = server.get_global_model().state_dict()
    for k, v in gm_state.items():
        if torch.isinf(v).any() or torch.isnan(v).any():
            print(f"  R{rnd} GLOBAL MODEL {k}: inf={torch.isinf(v).any()} nan={torch.isnan(v).any()}")
