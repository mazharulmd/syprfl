"""Diagnose FoolsGold: print per-client weights on attacked deltas."""
import numpy as np
import torch

from syprfl.attacks.attacks import AttackContext, build_attack
from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.defenses._flatten import stack_deltas
from syprfl.defenses.foolsgold import FoolsGold
from syprfl.fl.attacked_loop import assign_sybil_groups
from syprfl.fl.client import Client
from syprfl.models.mlp import build_mlp
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def main():
    set_seed(42)
    data = prepare_dataset("nbaiot", subsample_per_class=2000, seed=42)
    shards = partition_dirichlet(data.y_train, n_clients=10, alpha=0.5, seed=42)

    group_of, mal_ids = assign_sybil_groups(10, 0.3, 1, seed=42)
    logger.info("Malicious clients: %s", mal_ids)

    clients = [Client(cid, data.X_train[idx], data.y_train[idx], 64, 2, 0.01, "cpu")
               for cid, idx in enumerate(shards)]
    model = build_mlp(in_dim=data.n_features, n_classes=data.n_classes)
    attack = build_attack("A1_consistent", scale=2.0)
    rng = np.random.default_rng(42)

    fg = FoolsGold(n_clients=10)

    # run 5 rounds, print weights each round
    for rnd in range(1, 6):
        gstate = {k: v.clone() for k, v in model.state_dict().items()}
        deltas = []
        for c in clients:
            d = c.local_train(model)
            if c.client_id in group_of:
                ctx = AttackContext(rnd, gstate, 10, len(mal_ids),
                                    group_id=0, group_size=len(mal_ids), rng=rng)
                d = attack.craft(d, ctx)
            deltas.append(d)

        # replicate FoolsGold internal weight computation with printing
        M = stack_deltas(deltas)
        if fg.history is None:
            fg.history = torch.zeros(M.shape[0], M.shape[1])
        fg.history += M
        H = fg.history
        norms = H.norm(dim=1, keepdim=True) + fg.epsilon
        Hn = H / norms
        cs = (Hn @ Hn.t()).numpy()
        np.fill_diagonal(cs, 0.0)
        maxcs = cs.max(axis=1)
        wv_raw = 1.0 - maxcs

        logger.info("Round %d:", rnd)
        for i in range(10):
            tag = "SYBIL" if i in mal_ids else "honest"
            logger.info("  client %d [%-6s] maxcos=%.3f  raw_wv=%.3f",
                        i, tag, maxcs[i], wv_raw[i])


if __name__ == "__main__":
    main()
