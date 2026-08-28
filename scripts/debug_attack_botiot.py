import torch
from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet
from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate
from syprfl.models.mlp import build_mlp
from syprfl.utils.seeding import set_seed
from syprfl.attacks.attacks import build_attack, AttackContext
from syprfl.fl.attacked_loop import assign_sybil_groups
from syprfl.defenses._flatten import delta_to_vector

for atk_name in ["A1_consistent", "A2_multigroup", "A3_noisy", "A4_adaptive"]:
    set_seed(1)
    d = prepare_dataset("botiot", subsample_per_class=2000, seed=1)
    sh = partition_dirichlet(d.y_train, 10, alpha=0.5, seed=1)
    group_of, mal_ids = assign_sybil_groups(10, 0.3, 3 if atk_name=="A2_multigroup" else 1, 1)
    attack = build_attack(atk_name, scale=5.0)
    
    model = build_mlp(in_dim=d.n_features, n_classes=d.n_classes)
    clients = [Client(cid, d.X_train[idx], d.y_train[idx], 64, 2, 0.01, "cpu") for cid, idx in enumerate(sh)]
    server = Server(model, fedavg_aggregate, global_lr=1.0, device="cpu")
    rng = __import__('numpy').random.default_rng(1)
    
    for rnd in range(1, 10):
        gmodel = server.get_global_model()
        gstate = {k: v.detach().clone() for k, v in gmodel.state_dict().items()}
        deltas = []
        for client in clients:
            d_local = client.local_train(gmodel)
            if client.client_id in group_of:
                gid = group_of[client.client_id]
                ctx = AttackContext(round_idx=rnd, global_state=gstate, n_clients=10,
                                    n_malicious=len(mal_ids), group_id=gid, group_size=1, rng=rng)
                d_local = attack.craft(d_local, ctx)
            deltas.append(d_local)
        server.round(deltas, [float(c.n_samples) for c in clients])
        gm_state = server.get_global_model().state_dict()
        bad = any(torch.isinf(v).any() or torch.isnan(v).any() for v in gm_state.values())
        print(f"{atk_name:16s} R{rnd}: {'exploded' if bad else 'ok'}")
        if bad:
            break
