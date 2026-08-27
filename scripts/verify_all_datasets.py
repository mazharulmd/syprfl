"""Verify the raw datasets are laid out where the loaders expect them.

Run this before starting a long grid: a wrong directory layout is the most
common failure, and it is much cheaper to find out now than ten hours in.

``--check-only`` (the default) just loads each dataset and reports its
shape, which takes seconds. Drop it to additionally train a short FedAvg
run per dataset, confirming the whole pipeline end to end.

Usage::

    python scripts/verify_all_datasets.py                  # layout check
    python scripts/verify_all_datasets.py --train          # + FedAvg smoke
    python scripts/verify_all_datasets.py --datasets nbaiot
"""
from __future__ import annotations

import argparse

from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.fl.loop import run_fedavg
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)

EXPECTED = {
    "nbaiot": "~/syprfl/data/raw/nbaiot/<device>/{benign_traffic.csv,"
              "gafgyt_attacks/*.csv,mirai_attacks/*.csv}",
    "toniot": "~/syprfl/data/raw/toniot/train_test_network.csv",
    "botiot": "~/syprfl/data/raw/botiot/data_*.csv",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nbaiot", "toniot", "botiot"])
    ap.add_argument("--subsample", type=int, default=2000)
    ap.add_argument("--n-clients", type=int, default=50)
    ap.add_argument("--train", action="store_true",
                    help="also run a short FedAvg to check the full pipeline")
    args = ap.parse_args()

    failures = []
    for name in args.datasets:
        set_seed(42)
        logger.info("=" * 60)
        logger.info("DATASET: %s", name)
        try:
            data = prepare_dataset(name, subsample_per_class=args.subsample,
                                   seed=42)
        except Exception as e:
            logger.error("  FAILED to load: %s", e)
            logger.error("  expected layout: %s", EXPECTED.get(name, "?"))
            failures.append(name)
            continue

        shards = partition_dirichlet(data.y_train, n_clients=args.n_clients,
                                     alpha=0.5, seed=42)
        sizes = sorted(len(s) for s in shards)
        logger.info("  train=%s test=%s feats=%d classes=%d",
                    data.X_train.shape, data.X_test.shape,
                    data.n_features, data.n_classes)
        logger.info("  shards at n=%d: min=%d median=%d max=%d "
                    "(median is the DP record count m)",
                    args.n_clients, sizes[0], sizes[len(sizes) // 2], sizes[-1])

        if args.train:
            hist = run_fedavg(data=data, shards=shards, n_rounds=10,
                              batch_size=64, local_epochs=2, local_lr=0.01,
                              global_lr=1.0, device="cpu", eval_every=5)
            f = hist[-1]
            logger.info("  FedAvg smoke: acc=%.4f f1_macro=%.4f",
                        f["accuracy"], f["f1_macro"])

    logger.info("=" * 60)
    if failures:
        logger.error("Datasets not loadable: %s", failures)
        logger.error("Fix the layout (see docs/RUNBOOK.md) before running "
                     "the grid.")
        raise SystemExit(1)
    logger.info("All %d dataset(s) load correctly.", len(args.datasets))


if __name__ == "__main__":
    main()
