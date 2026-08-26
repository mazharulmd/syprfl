"""Test completed A4 (projection-aware) and A6 (backdoor+ASR)."""
from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger("a4a6")

def main():
    data = prepare_dataset("nbaiot", subsample_per_class=2000, seed=42)
    shards = partition_dirichlet(data.y_train, 10, 0.5, 42)
    skw = {"k":64,"clip_C":15.0,"noise_sigma":0.5,"gamma":1.5}

    # A4 vs fedavg and vs syprfl
    for dname,dkw in [("fedavg",{}),("syprfl",skw)]:
        set_seed(42)
        h=run_defended(data,shards,defense_name=dname,defense_kwargs=dkw,
                       attack_name="A4_adaptive",mal_fraction=0.3,
                       attack_kwargs={"scale":2.0,"spread":6.0},n_rounds=20,seed=42)
        logger.info("A4 vs %-8s acc=%.4f", dname, h[-1]["accuracy"])

    # A6 backdoor vs fedavg and vs syprfl (report ASR)
    for dname,dkw in [("fedavg",{}),("syprfl",skw)]:
        set_seed(42)
        h=run_defended(data,shards,defense_name=dname,defense_kwargs=dkw,
                       attack_name="A6_backdoor",mal_fraction=0.3,
                       n_rounds=20,seed=42,a6_source=1,a6_target=0,a6_boost=3.0)
        logger.info("A6 vs %-8s acc=%.4f ASR=%.4f", dname,
                    h[-1]["accuracy"], h[-1].get("asr",-1))

if __name__=="__main__":
    main()
