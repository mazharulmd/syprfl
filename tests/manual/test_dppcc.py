"""Test DP-PCC detection: does it flag the coordinated Sybils?"""
import numpy as np

from syprfl.attacks.attacks import AttackContext, build_attack
from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.defenses.dppcc import DPPCC
from syprfl.fl.attacked_loop import assign_sybil_groups
from syprfl.fl.client import Client
from syprfl.models.mlp import build_mlp
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger("dppcc_test")

def main():
    set_seed(42)
    data = prepare_dataset("nbaiot", subsample_per_class=2000, seed=42)
    shards = partition_dirichlet(data.y_train, 10, 0.5, 42)
    group_of, mal_ids = assign_sybil_groups(10, 0.3, 1, seed=42)
    logger.info("True Sybils: %s", mal_ids)

    clients=[Client(i, data.X_train[s], data.y_train[s],64,2,0.01,"cpu") for i,s in enumerate(shards)]
    m = build_mlp(data.n_features, data.n_classes)
    attack = build_attack("A1_consistent", scale=2.0)
    rng = np.random.default_rng(42)
    dppcc = DPPCC(k=64, clip_C=15.0, noise_sigma=0.5, gamma=2.0)

    for rnd in range(1,6):
        gstate={k:v.clone() for k,v in m.state_dict().items()}
        deltas=[]
        for c in clients:
            d=c.local_train(m)
            if c.client_id in group_of:
                ctx=AttackContext(rnd,gstate,10,len(mal_ids),group_id=0,group_size=len(mal_ids),rng=rng)
                d=attack.craft(d,ctx)
            deltas.append(d)
        w, flagged, info = dppcc.detect(deltas)
        detected = sorted(flagged)
        tp = len(set(detected) & set(mal_ids))
        fp = len(set(detected) - set(mal_ids))
        logger.info("Round %d: flagged=%s (TP=%d/%d FP=%d) tau=%.3f",
                    rnd, detected, tp, len(mal_ids), fp,
                    info["tau"] if info["tau"] else -1)

if __name__=="__main__":
    main()
