"""SyPrFL end-to-end vs A1, compared to fedavg/foolsgold/secagg."""
from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger("syprfl_test")

def main():
    data = prepare_dataset("nbaiot", subsample_per_class=2000, seed=42)
    shards = partition_dirichlet(data.y_train, 10, 0.5, 42)
    res={}
    # clean syprfl
    set_seed(42)
    h=run_defended(data,shards,defense_name="syprfl",
                   defense_kwargs={"k":64,"clip_C":15.0,"noise_sigma":0.5,"gamma":1.5},
                   attack_name=None,mal_fraction=0.0,n_rounds=20,seed=42)
    res["syprfl_clean"]=h[-1]["accuracy"]
    # syprfl under A1
    set_seed(42)
    h=run_defended(data,shards,defense_name="syprfl",
                   defense_kwargs={"k":64,"clip_C":15.0,"noise_sigma":0.5,"gamma":1.5},
                   attack_name="A1_consistent",mal_fraction=0.3,
                   attack_kwargs={"scale":2.0},n_rounds=20,seed=42)
    res["syprfl_A1"]=h[-1]["accuracy"]
    # reference: fedavg under A1 (no defense)
    set_seed(42)
    h=run_defended(data,shards,defense_name="fedavg",
                   attack_name="A1_consistent",mal_fraction=0.3,
                   attack_kwargs={"scale":2.0},n_rounds=20,seed=42)
    res["fedavg_A1"]=h[-1]["accuracy"]

    logger.info("="*50)
    for k,v in res.items():
        logger.info("  %-16s acc=%.4f", k, v)

if __name__=="__main__":
    main()
