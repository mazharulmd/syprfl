"""Run FedAvg under each attack to confirm the attacks degrade the model.

Baseline (no attack) vs each attack at a fixed malicious fraction.
We expect accuracy to DROP under attack -- if it does not, the attack
is not biting and needs strengthening before defenses are built.
"""
from __future__ import annotations

import argparse

from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.fl.attacked_loop import run_fedavg_attacked
from syprfl.fl.loop import run_fedavg
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nbaiot")
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--clients", type=int, default=10)
    p.add_argument("--mal-fraction", type=float, default=0.3)
    p.add_argument("--subsample", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    data = prepare_dataset(args.dataset, subsample_per_class=args.subsample, seed=args.seed)
    shards = partition_dirichlet(data.y_train, n_clients=args.clients,
                                 alpha=args.alpha, seed=args.seed)

    results = {}

    # --- Clean baseline ---
    logger.info("#" * 60)
    logger.info("# CLEAN (no attack)")
    logger.info("#" * 60)
    set_seed(args.seed)
    h = run_fedavg(data, shards, n_rounds=args.rounds, batch_size=64,
                   local_epochs=2, local_lr=0.01, global_lr=1.0,
                   device="cpu", eval_every=args.rounds)  # only final eval
    results["clean"] = h[-1]["accuracy"]

    # --- Each attack ---
    attacks = [
        ("A1_consistent", 1, {}),
        ("A2_multigroup", 3, {}),
        ("A3_noisy",      1, {}),
        ("A5_mixed",      2, {}),
        ("A6_backdoor",   1, {}),
        # A4 skipped here (stub == A1 until Stage 8)
    ]

    for name, ngroups, kw in attacks:
        logger.info("#" * 60)
        logger.info("# ATTACK: %s (groups=%d, mal=%.0f%%)",
                    name, ngroups, 100 * args.mal_fraction)
        logger.info("#" * 60)
        set_seed(args.seed)
        h = run_fedavg_attacked(
            data, shards, attack_name=name,
            mal_fraction=args.mal_fraction, n_groups=ngroups,
            n_rounds=args.rounds, batch_size=64, local_epochs=2,
            local_lr=0.01, global_lr=1.0, device="cpu",
            eval_every=args.rounds, attack_kwargs=kw, seed=args.seed,
        )
        results[name] = h[-1]["accuracy"]

    # --- Summary ---
    logger.info("=" * 60)
    logger.info("SUMMARY (dataset=%s, mal=%.0f%%, %d rounds)",
                args.dataset, 100 * args.mal_fraction, args.rounds)
    logger.info("=" * 60)
    clean = results["clean"]
    logger.info("  %-16s acc=%.4f  (baseline)", "clean", clean)
    for name in results:
        if name == "clean":
            continue
        drop = clean - results[name]
        logger.info("  %-16s acc=%.4f  drop=%.4f %s",
                    name, results[name], drop,
                    "<-- bites" if drop > 0.02 else "<-- WEAK")


if __name__ == "__main__":
    main()
