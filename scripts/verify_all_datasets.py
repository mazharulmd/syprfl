"""Verify all three datasets run through the FedAvg pipeline."""
from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.fl.loop import run_fedavg
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def main():
    for name in ["nbaiot", "toniot", "botiot"]:
        set_seed(42)
        logger.info("=" * 55)
        logger.info("DATASET: %s", name)
        logger.info("=" * 55)
        data = prepare_dataset(name, subsample_per_class=2000, seed=42)
        logger.info("%s: train=%s test=%s feats=%d classes=%d",
                    name, data.X_train.shape, data.X_test.shape,
                    data.n_features, data.n_classes)
        shards = partition_dirichlet(data.y_train, n_clients=10, alpha=0.5, seed=42)
        hist = run_fedavg(data=data, shards=shards, n_rounds=10,
                          batch_size=64, local_epochs=2, local_lr=0.01,
                          global_lr=1.0, device="cpu", eval_every=5)
        f = hist[-1]
        logger.info("%s FINAL: acc=%.4f f1_macro=%.4f",
                    name, f["accuracy"], f["f1_macro"])


if __name__ == "__main__":
    main()
