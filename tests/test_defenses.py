"""Test that robust defenses recover accuracy under the A1 attack."""
from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def main():
    set_seed(42)
    data = prepare_dataset("nbaiot", subsample_per_class=2000, seed=42)
    shards = partition_dirichlet(data.y_train, n_clients=10, alpha=0.5, seed=42)

    defenses = ["fedavg", "krum", "multikrum", "median", "trimmed_mean"]
    results = {}

    # clean reference with fedavg
    set_seed(42)
    h = run_defended(data, shards, defense_name="fedavg",
                     attack_name=None, mal_fraction=0.0,
                     n_rounds=20, seed=42)
    results["fedavg_clean"] = h[-1]["accuracy"]

    # each defense under A1 attack (scale 2 -> strong but not nuclear)
    for d in defenses:
        set_seed(42)
        h = run_defended(
            data, shards, defense_name=d,
            attack_name="A1_consistent", mal_fraction=0.3, n_groups=1,
            attack_kwargs={"scale": 2.0},
            n_rounds=20, seed=42,
        )
        results[f"{d}_A1"] = h[-1]["accuracy"]

    logger.info("=" * 55)
    logger.info("DEFENSE COMPARISON under A1 (30%% Sybil, scale=2)")
    logger.info("=" * 55)
    logger.info("  %-20s acc=%.4f", "fedavg (CLEAN ref)", results["fedavg_clean"])
    for d in defenses:
        logger.info("  %-20s acc=%.4f", d + " (A1)", results[f"{d}_A1"])


if __name__ == "__main__":
    main()
