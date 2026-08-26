"""Test FoolsGold and FLTrust under the A1 Sybil attack."""
import numpy as np

from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def main():
    set_seed(42)
    data = prepare_dataset("nbaiot", subsample_per_class=2000, seed=42)
    shards = partition_dirichlet(data.y_train, n_clients=10, alpha=0.5, seed=42)

    # small root set for FLTrust: sample 200 from training pool
    rng = np.random.default_rng(0)
    root_idx = rng.choice(data.X_train.shape[0], 200, replace=False)
    root_data = (data.X_train[root_idx], data.y_train[root_idx])

    results = {}

    set_seed(42)
    h = run_defended(data, shards, defense_name="foolsgold",
                     attack_name="A1_consistent", mal_fraction=0.3,
                     attack_kwargs={"scale": 2.0}, n_rounds=20, seed=42)
    results["foolsgold_A1"] = h[-1]["accuracy"]

    set_seed(42)
    h = run_defended(data, shards, defense_name="fltrust",
                     attack_name="A1_consistent", mal_fraction=0.3,
                     attack_kwargs={"scale": 2.0}, n_rounds=20, seed=42,
                     root_data=root_data)
    results["fltrust_A1"] = h[-1]["accuracy"]

    logger.info("=" * 55)
    logger.info("FoolsGold + FLTrust under A1 (30%% Sybil, scale=2)")
    logger.info("=" * 55)
    for k, v in results.items():
        logger.info("  %-18s acc=%.4f", k, v)


if __name__ == "__main__":
    main()
