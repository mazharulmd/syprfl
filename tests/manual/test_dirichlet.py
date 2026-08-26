"""Test Dirichlet non-IID partitioning and run FedAvg on it."""
from syprfl.data.partition import partition_dirichlet, partition_summary
from syprfl.data.prepare import prepare_nbaiot
from syprfl.fl.loop import run_fedavg
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def main():
    set_seed(42)
    data = prepare_nbaiot(subsample_per_class=2000, seed=42)
    logger.info("Data: train=%s test=%s classes=%d",
                data.X_train.shape, data.X_test.shape, data.n_classes)

    # Non-IID partition
    shards = partition_dirichlet(data.y_train, n_clients=10, alpha=0.5, seed=42)
    logger.info("Per-client class distribution:\n%s",
                partition_summary(shards, data.y_train))

    # Run a short FedAvg to confirm it still converges under non-IID
    logger.info("Running 15-round FedAvg under non-IID (alpha=0.5)...")
    history = run_fedavg(
        data=data, shards=shards, n_rounds=15,
        batch_size=64, local_epochs=2, local_lr=0.01, global_lr=1.0,
        device="cpu",
    )
    final = history[-1]
    logger.info("Non-IID FedAvg FINAL: acc=%.4f f1_macro=%.4f",
                final["accuracy"], final["f1_macro"])


if __name__ == "__main__":
    main()
