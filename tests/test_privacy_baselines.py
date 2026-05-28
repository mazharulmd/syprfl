"""Privacy baselines: behaviour clean vs under A1 Sybil attack.

Demonstrates the core gap:
  - SecAgg and DP-FedAvg work fine when clean, but have NO Sybil defense,
    so they collapse under A1 (just like FedAvg).
  - This is the opposite failure mode from robust defenses (which lack
    privacy). SyPrFL is designed to cover both.
"""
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

    res = {}
    for dname, dkw in [("secagg", {}),
                       ("dp_fedavg", {"clip_C": 15.0, "noise_sigma": 0.001})]:
        # clean
        set_seed(42)
        h = run_defended(data, shards, defense_name=dname, defense_kwargs=dkw,
                         attack_name=None, mal_fraction=0.0, n_rounds=20, seed=42)
        res[f"{dname}_clean"] = h[-1]["accuracy"]
        # under A1
        set_seed(42)
        h = run_defended(data, shards, defense_name=dname, defense_kwargs=dkw,
                         attack_name="A1_consistent", mal_fraction=0.3,
                         attack_kwargs={"scale": 2.0}, n_rounds=20, seed=42)
        res[f"{dname}_A1"] = h[-1]["accuracy"]

    logger.info("=" * 55)
    logger.info("PRIVACY BASELINES: clean vs A1 Sybil (30%%)")
    logger.info("=" * 55)
    for k, v in res.items():
        logger.info("  %-18s acc=%.4f", k, v)
    logger.info("-" * 55)
    logger.info("Expectation: clean works; A1 collapses (no Sybil defense).")


if __name__ == "__main__":
    main()
