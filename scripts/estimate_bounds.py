"""Measure rho_H, rho_S and the Section 7 constants on real runs.

Section 8 promises empirical estimates of the honest heterogeneity floor
:math:`\\rho_H`; Reviewer 2 asked for them on all three datasets
(comment 10) and for :math:`\\kappa(\\rho_S,\\rho_H)` to be defined and
bounded (comment 12). This script produces both, per dataset, by running
SyPrFL for a short horizon and reading the geometry off the projections
the detector actually saw:

* :math:`\\rho_H` -- mean pairwise projection distance among honest clients;
* :math:`\\rho_S` -- the same within a Sybil group;
* the separation ratio :math:`\\rho_S/\\rho_H`, which is what
  Definition 6's detectability condition is about;
* the Theorem 2 error bounds evaluated at the measured cohesions;
* :math:`\\kappa`, its perfect-detection floor, and
  :math:`\\varepsilon_{\\mathrm{FN}}` from :mod:`syprfl.analysis.bounds`;
* the *measured* left-hand side of Eq. (20), so that the inequality
  ``bias_ratio <= kappa + eps_FN`` can be checked rather than assumed.

Usage::

    python scripts/estimate_bounds.py --datasets nbaiot toniot botiot \\
        --attacks A1_consistent A3_noisy --rounds 15 --seeds 42 1 7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from syprfl.analysis.bounds import (
    epsilon_fn,
    fn_bound,
    fp_bound,
    kappa,
    kappa_floor,
    sybil_cohesion_ceiling,
)
from syprfl.data.partition import partition_dirichlet
from syprfl.data.prepare import prepare_dataset
from syprfl.fl.attacked_loop import assign_sybil_groups
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def measure(dataset, attack, seed, cfg):
    set_seed(seed)
    data = prepare_dataset(dataset, subsample_per_class=cfg["subsample"],
                           seed=seed)
    shards = partition_dirichlet(data.y_train, cfg["n_clients"],
                                 alpha=cfg["alpha"], seed=seed)
    hist = run_defended(
        data, shards, defense_name="syprfl",
        defense_kwargs={"k": cfg["k"], "clip_C": cfg["clip_C"],
                        "agg_clip_C": cfg["agg_clip_C"],
                        "noise_sigma": cfg["sigma"], "gamma": cfg["gamma"],
                        "t_cal": cfg["t_cal"], "tau_mode": cfg["tau_mode"],
                        "total_rounds": cfg["rounds"],
                        "records_per_client": cfg.get("records_per_client")},
        attack_name=attack, mal_fraction=cfg["mal_fraction"],
        n_groups=cfg["n_groups"], attack_kwargs={"scale": cfg["scale"]},
        n_rounds=cfg["rounds"], seed=seed, eval_every=cfg["rounds"],
        measure_geometry=False,
    )
    _, mal_ids = assign_sybil_groups(cfg["n_clients"], cfg["mal_fraction"],
                                     cfg["n_groups"], seed)
    post = [r for r in hist if r.get("calibrating") is False]
    if not post:
        post = hist
    return {
        "rho_H": _mean(post, "rho_H"),
        "rho_S": _mean(post, "rho_S"),
        "sigma_H": _mean(post, "sigma_H"),
        "tau": _mean(post, "tau"),
        "threshold": _mean(post, "threshold"),
        "bias_ratio": _mean(post, "bias_ratio"),
        "det_f1": _mean(post, "det_f1"),
        "det_recall": _mean(post, "det_recall"),
        "n_mal": len(mal_ids),
        "group_size": max(1, len(mal_ids) // max(1, cfg["n_groups"])),
    }


def _mean(rows, key):
    vals = [r[key] for r in rows
            if r.get(key) is not None and not _isnan(r[key])]
    return float(np.mean(vals)) if vals else float("nan")


def _isnan(v):
    return isinstance(v, float) and np.isnan(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["nbaiot", "toniot", "botiot"])
    ap.add_argument("--attacks", nargs="+",
                    default=["A1_consistent", "A3_noisy", "A4_adaptive"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 7])
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--n-clients", type=int, default=50)
    ap.add_argument("--mal-fraction", type=float, default=0.3)
    ap.add_argument("--n-groups", type=int, default=1)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--clip", type=float, default=50.0)
    ap.add_argument("--agg-clip", type=float, default=15.0)
    ap.add_argument("--t-cal", type=int, default=5)
    ap.add_argument("--tau-mode", default="global")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--subsample", type=int, default=2000)
    ap.add_argument("--records-per-client", type=int, default=4000)
    ap.add_argument("--outdir", default="results/bounds")
    args = ap.parse_args()

    cfg = {"rounds": args.rounds, "n_clients": args.n_clients,
           "mal_fraction": args.mal_fraction, "n_groups": args.n_groups,
           "k": args.k, "sigma": args.sigma, "gamma": args.gamma,
           "clip_C": args.clip, "agg_clip_C": args.agg_clip,
           "t_cal": args.t_cal, "tau_mode": args.tau_mode,
           "alpha": args.alpha, "subsample": args.subsample, "scale": 5.0,
           "records_per_client": args.records_per_client}

    header = (f"{'dataset':9s} {'attack':15s} {'rho_H':>9s} {'rho_S':>9s} "
              f"{'rS/rH':>7s} {'tau/g':>9s} {'Pr[FP]':>9s} {'Pr[FN]':>9s} "
              f"{'kappa':>8s} {'k_floor':>8s} {'eps_FN':>8s} {'bias':>8s} "
              f"{'detF1':>7s}")
    lines = [
        "Measured detection geometry and Section 7 constants",
        "=" * len(header),
        (f"n={args.n_clients}, f/n={args.mal_fraction}, k={args.k}, "
        f"sigma={args.sigma}, gamma={args.gamma}, C_proj={args.clip}, "
        f"C_agg={args.agg_clip}, T={args.rounds}, "
        f"seeds={args.seeds}, means over post-calibration rounds"),
        "",
        header,
        "-" * len(header),
    ]

    rows = []
    for dataset in args.datasets:
        for attack in args.attacks:
            per_seed = []
            for seed in args.seeds:
                try:
                    per_seed.append(measure(dataset, attack, seed, cfg))
                except Exception as e:
                    logger.error("%s/%s/seed%d failed: %s", dataset, attack,
                                 seed, e)
            if not per_seed:
                continue
            m = {key: float(np.nanmean([p[key] for p in per_seed]))
                 for key in per_seed[0]}
            g = int(round(m["group_size"]))
            f = int(round(m["n_mal"]))
            mu_S_ceiling = sybil_cohesion_ceiling(m["rho_S"], args.sigma,
                                                  args.k)
            pfp = fp_bound(g, m["rho_H"], m["threshold"], args.sigma)
            pfn = fn_bound(g, m["rho_S"], m["threshold"], args.sigma)
            kap = kappa(args.n_clients, f, [g] * args.n_groups, args.agg_clip,
                        m["sigma_H"])
            kfl = kappa_floor(args.n_clients, f, args.n_groups, args.agg_clip,
                              m["sigma_H"])
            efn = epsilon_fn(args.n_clients, f, [g] * args.n_groups, pfn,
                             args.agg_clip, m["sigma_H"])
            lines.append(
                f"{dataset:9s} {attack:15s} {m['rho_H']:9.3f} "
                f"{m['rho_S']:9.3f} {m['rho_S']/max(m['rho_H'],1e-9):7.3f} "
                f"{m['threshold']:9.3f} {pfp:9.2e} {pfn:9.2e} {kap:8.3f} "
                f"{kfl:8.3f} {efn:8.3f} {m['bias_ratio']:8.3f} "
                f"{m['det_f1']:7.3f}")
            rows.append({"dataset": dataset, "attack": attack,
                         "rho_H": m["rho_H"], "rho_S": m["rho_S"],
                         "ratio": m["rho_S"] / max(m["rho_H"], 1e-9),
                         "mu_S_ceiling": mu_S_ceiling,
                         "threshold": m["threshold"], "pr_fp": pfp,
                         "pr_fn": pfn, "kappa": kap, "kappa_floor": kfl,
                         "eps_fn": efn, "bias_ratio": m["bias_ratio"],
                         "det_f1": m["det_f1"], "sigma_H": m["sigma_H"]})

    lines += [
        "",
        "Reading:",
        ("  rS/rH < 1 is Definition 6's detectability condition; the smaller "
        "it is, the further Pr[FN] falls."),
        ("  kappa is the detected-Sybil term of Eq. (20) as defined in "
        "syprfl/analysis/bounds.py; k_floor is what survives *perfect* "
        "detection, since a flagged group of size |g| still keeps the weight "
        "of one honest client by Eq. (11). kappa therefore decreases with "
        "the separation but does not vanish -- the theorem's 'kappa -> 0 as "
        "rho_S/rho_H -> 0' should be stated as this floor."),
        ("  bias is the measured left-hand side of Eq. (20); the bound holds "
        "for a row when bias <= kappa + eps_FN."),
    ]
    text = "\n".join(lines)
    print(text)

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bounds.txt").write_text(text + "\n")
    if rows:
        import csv as _csv
        with open(out / "bounds.csv", "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    logger.info("Written to %s", out)


if __name__ == "__main__":
    main()
