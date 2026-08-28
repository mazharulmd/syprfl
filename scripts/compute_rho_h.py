"""Measure rho_H: the non-IID floor of honest clients in projection space.

Reviewer R2-10 asks what the *measured* separation between honest clients
is, so that the detector's flagging threshold (and the spread an adaptive
attacker must buy to hide) can be justified against real data rather than a
hand-set constant.

rho_H is defined here as the round-averaged MINIMUM pairwise Euclidean
distance between honest clients' DP-noised projections. The minimum (not the
mean) is the operative quantity: it is the closest any two *honest*,
non-colluding clients come to looking like each other, so any coordinated
group tighter than rho_H is separable from honest non-IID scatter, and any
attacker wanting to hide must spread its members by at least rho_H.

This runs a clean FedAvg loop (no attack, all clients honest) and projects
every client's delta each round through the same DP-PCC machinery the
defense uses, with the same k / clip_C / noise_sigma, so the number is
directly comparable to the detector's operating point.

    python scripts/compute_rho_h.py --datasets nbaiot toniot botiot
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet, partition_iid
from syprfl.defenses.dppcc import make_projection, project_updates
from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate
from syprfl.models.mlp import build_mlp
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)

RESULTS_DIR = Path.home() / "syprfl" / "results"


def pairwise_stats(P):
    """(min, mean, max) pairwise Euclidean distance among rows of P."""
    diff = P[:, None, :] - P[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(len(P), k=1)
    v = d[iu]
    return float(v.min()), float(v.mean()), float(v.max())


def measure(dataset, seed, n_clients, alpha, rounds, subsample,
            k, clip_C, noise_sigma, local_epochs, batch_size, local_lr):
    """Run one clean FL trajectory, return per-round honest projection stats."""
    set_seed(seed)
    data = prepare_dataset(dataset, subsample_per_class=subsample, seed=seed)
    if alpha is None:
        shards = partition_iid(data.X_train.shape[0], n_clients, seed=seed)
    else:
        shards = partition_dirichlet(data.y_train, n_clients, alpha=alpha, seed=seed)

    clients = [Client(cid, data.X_train[idx], data.y_train[idx],
                      batch_size, local_epochs, local_lr, "cpu")
               for cid, idx in enumerate(shards)]

    model = build_mlp(in_dim=data.n_features, n_classes=data.n_classes)
    server = Server(model, fedavg_aggregate, global_lr=1.0, device="cpu")

    Pi = None
    rng = np.random.default_rng(seed)
    per_round = []

    for _ in range(1, rounds + 1):
        gmodel = server.get_global_model()
        deltas, weights = [], []
        for c in clients:
            deltas.append(c.local_train(gmodel))
            weights.append(float(c.n_samples))

        if Pi is None:
            from syprfl.defenses._flatten import delta_to_vector
            d_full = delta_to_vector(deltas[0]).shape[0]
            # same seed as DPPCC's default so this is the very matrix the
            # defense would use
            Pi = make_projection(d_full, k, seed=42)

        P = project_updates(deltas, Pi, clip_C, noise_sigma, rng)
        mn, mean, mx = pairwise_stats(P)
        per_round.append({"min": mn, "mean": mean, "max": mx})

        server.round(deltas, weights)

    return per_round


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["nbaiot", "toniot", "botiot"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 7])
    ap.add_argument("--n-clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--subsample", type=int, default=2000)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--clip-C", type=float, default=50.0)
    ap.add_argument("--noise-sigma", type=float, default=0.5)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--local-lr", type=float, default=0.01)
    ap.add_argument("--out", default=str(RESULTS_DIR / "rho_h.csv"))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows, summary = [], {}
    for ds in args.datasets:
        mins_all = []
        for seed in args.seeds:
            pr = measure(ds, seed, args.n_clients, args.alpha, args.rounds,
                         args.subsample, args.k, args.clip_C, args.noise_sigma,
                         args.local_epochs, args.batch_size, args.local_lr)
            mins = np.array([r["min"] for r in pr])
            means = np.array([r["mean"] for r in pr])
            mins_all.append(mins)
            rows.append({
                "dataset": ds, "seed": seed, "n_clients": args.n_clients,
                "alpha": args.alpha, "k": args.k,
                "noise_sigma": args.noise_sigma, "rounds": args.rounds,
                "rho_H_min_mean": round(float(mins.mean()), 4),
                "rho_H_min_sd": round(float(mins.std()), 4),
                "pairwise_mean": round(float(means.mean()), 4),
            })
            logger.info("%s seed=%d | rho_H (round-avg min) = %.3f +/- %.3f | "
                        "mean pairwise = %.3f",
                        ds, seed, mins.mean(), mins.std(), means.mean())

        stacked = np.concatenate(mins_all)
        summary[ds] = {"rho_H": round(float(stacked.mean()), 4),
                       "sd": round(float(stacked.std()), 4)}

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 62)
    print("rho_H  (round-averaged min pairwise honest projection distance)")
    print(f"  k={args.k}  noise_sigma={args.noise_sigma}  clip_C={args.clip_C}  "
          f"alpha={args.alpha}  n={args.n_clients}")
    print("=" * 62)
    for ds, s in summary.items():
        print(f"  {ds:8s}  rho_H = {s['rho_H']:8.3f}  (SD {s['sd']:.3f})")
    print("=" * 62)
    print(json.dumps(summary, indent=2))
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
