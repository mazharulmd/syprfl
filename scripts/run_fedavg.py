"""Run vanilla FedAvg on N-BaIoT (Stage 3)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from syprfl.data.prepare import prepare_nbaiot
from syprfl.data.partition import partition_iid
from syprfl.fl.loop import run_fedavg
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--clients", type=int, default=10)
    p.add_argument("--subsample", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--local-lr", type=float, default=0.01)
    p.add_argument("--global-lr", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    logger.info("=" * 60)
    logger.info("Stage 3: Vanilla FedAvg on N-BaIoT")
    logger.info("=" * 60)
    logger.info("Args: %s", vars(args))

    data = prepare_nbaiot(subsample_per_class=args.subsample, seed=args.seed)
    shards = partition_iid(data.X_train.shape[0], args.clients, seed=args.seed)

    history = run_fedavg(
        data=data,
        shards=shards,
        n_rounds=args.rounds,
        batch_size=args.batch_size,
        local_epochs=args.local_epochs,
        local_lr=args.local_lr,
        global_lr=args.global_lr,
        device=args.device,
    )

    out = Path.home() / "syprfl" / "results" / "fedavg_history.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(args), "history": history}, indent=2))

    final = history[-1]
    logger.info("=" * 60)
    logger.info("FINAL: acc=%.4f | f1_macro=%.4f", final["accuracy"], final["f1_macro"])
    logger.info("Saved history -> %s", out)


if __name__ == "__main__":
    main()
