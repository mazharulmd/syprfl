"""Experiment runner: sweep defenses x attacks x datasets x seeds x setting.

Reads a YAML config and runs every combination through the defended loop,
appending one row per run to a results CSV. Resumable: a run already
present in the CSV is skipped.

Any of ``alpha`` (non-IID concentration), ``n_clients``, ``arch``, and
``rounds`` may be given as a list, in which case they join the sweep. That
is what the revision's scaling studies use: ``n_clients: [10, 20, 50, 100]``
for the cross-silo regime, ``alpha: [null, 1.0, 0.5, 0.1]`` for multiple
non-IID settings, ``arch: [mlp, cnn1d, gru]`` for the architecture study,
and ``rounds: [30, 200]`` to reconcile the experimental horizon with the
one used in the convergence analysis.

Each row carries not just the final metrics but the detection quality,
the measured cohesion geometry (rho_H, rho_S), the empirical robustness
ratio of Eq. (20), and the DP budget the run actually spent.

Usage::

    python scripts/run_experiments.py --config configs/full.yaml
    python scripts/run_experiments.py --config configs/full.yaml --dry-run
"""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np
import yaml

from syprfl.data.partition import partition_dirichlet, partition_iid
from syprfl.data.prepare import prepare_dataset
from syprfl.defenses.registry import capabilities
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)

RESULTS_DIR = Path.home() / "syprfl" / "results"
CSV_COLUMNS = [
    # setting
    "dataset", "defense", "attack", "mal_fraction", "n_groups", "seed",
    "alpha", "n_clients", "rounds", "arch", "scale",
    # headline metrics
    "final_acc", "final_f1", "final_asr", "runtime_s",
    # detection quality (Section 9.4)
    "det_precision", "det_recall", "det_f1", "n_flagged",
    # analysis quantities (Section 7)
    "rho_H", "rho_S", "sigma_H", "bias_ratio", "mal_weight_mass", "tau",
    # privacy budget actually spent
    "dp_sigma", "dp_epsilon_total", "dp_epsilon_round", "dp_sens_mode",
    "dp_unit", "dp_delta",
    # SyPrFL knobs that vary across the ablations
    "k", "clip_C", "agg_clip_C", "gamma", "t_cal", "tau_mode", "trust_power",
    "min_cluster_size", "noise_sigma", "records_per_client", "train_records",
    # capability flags, so the comparison table is generated not hand-kept
    "hides_updates", "dp", "sybil_aware",
]

# The fields that identify a run for resume purposes.
KEY_FIELDS = ("dataset", "defense", "attack", "mal_fraction", "seed",
              "alpha", "n_clients", "rounds", "arch")


def _parse_shard(spec):
    """Parse an ``i/N`` shard spec into a zero-based ``(index, count)``."""
    if not spec:
        return 0, 1
    i, n = spec.split("/")
    i, n = int(i), int(n)
    if not 1 <= i <= n:
        raise ValueError(f"bad --shard {spec!r}: need 1 <= i <= N")
    return i - 1, n


def _as_list(value):
    return value if isinstance(value, list) else [value]


def load_done(csv_path):
    """Return the set of run-keys already in the CSV (for resuming)."""
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                done.add(tuple(str(row.get(k, "")) for k in KEY_FIELDS))
    return done


def _run_key(dataset, defense, attack, mal_fraction, seed, alpha, n_clients,
             rounds, arch):
    return tuple(str(v) for v in (dataset, defense, attack, mal_fraction, seed,
                                  alpha, n_clients, rounds, arch))


def syprfl_kwargs(cfg, rounds, records_per_client=None):
    """DP-PCC / SyPrFL parameters shared by SyPrFL and FoolsGold+DP.

    ``records_per_client`` decides the DP granularity, and it must match
    the run's *actual* shard sizes: the record-level sensitivity is
    ``2C/m``, so a stale value silently reports the wrong epsilon. The
    caller passes the measured median shard size; a config value, if
    present, overrides it (use ``records_per_client: null`` to ask for
    client-level accounting instead).
    """
    if "records_per_client" in cfg:
        records_per_client = cfg["records_per_client"]
    kw = {
        "k": cfg.get("k", 64),
        "clip_C": cfg.get("dppcc_clip", 50.0),
        "noise_sigma": cfg.get("dppcc_noise", 0.5),
        "delta": cfg.get("dp_delta", 1e-5),
        "total_rounds": rounds,
        "records_per_client": records_per_client,
        "sensitivity_mode": cfg.get("dp_sensitivity_mode", "jl"),
    }
    if cfg.get("target_epsilon") is not None:
        kw["target_epsilon"] = cfg["target_epsilon"]
    return kw


def run_one(cfg, dataset, defense, attack, mal_fraction, seed, alpha,
            n_clients, rounds, arch):
    set_seed(seed)
    sub = cfg.get("subsample", 2000)
    data = prepare_dataset(dataset, subsample_per_class=sub, seed=seed)

    if alpha is None:
        shards = partition_iid(data.X_train.shape[0], n_clients, seed=seed)
    else:
        shards = partition_dirichlet(data.y_train, n_clients, alpha=alpha,
                                     seed=seed)

    # DP granularity follows the shards this run actually produced
    records_per_client = int(np.median([len(sh) for sh in shards]))

    # attack config
    n_groups = 1
    attack_kwargs = {}
    scale = cfg.get("scale", 2.0)
    if attack and attack != "none":
        if attack == "A2_multigroup":
            n_groups = cfg.get("a2_groups", 3)
        if attack == "A5_mixed":
            n_groups = 2
        if attack in ("A1_consistent", "A2_multigroup", "A3_noisy",
                      "A4_adaptive", "A5_mixed", "A7_calibration"):
            attack_kwargs["scale"] = scale
        if attack == "A4_adaptive":
            attack_kwargs["spread"] = cfg.get("a4_spread", 6.0)
        if attack == "A7_calibration":
            attack_kwargs["t_cal"] = cfg.get("t_cal", 5)
            attack_kwargs["jitter"] = cfg.get("a7_jitter", 0.0)

    # defense config
    defense_kwargs = {}
    root_data = None
    if defense == "syprfl":
        defense_kwargs = syprfl_kwargs(cfg, rounds, records_per_client)
        defense_kwargs.update({
            "agg_clip_C": cfg.get("agg_clip", 15.0),
            "gamma": cfg.get("gamma", 1.5),
            "alpha": cfg.get("tau_alpha", 0.8),
            "t_cal": cfg.get("t_cal", 5),
            "tau_mode": cfg.get("tau_mode", "global"),
            "trim_frac": cfg.get("trim_frac", 0.25),
            "min_cluster_size": cfg.get("min_cluster_size", 2),
            "trust_power": cfg.get("trust_power", 1.0),
            "secagg_mode": cfg.get("secagg_mode", "ideal"),
        })
    elif defense in ("foolsgold_dp", "foolsgold_dp_proj"):
        defense_kwargs = syprfl_kwargs(cfg, rounds, records_per_client)
        defense_kwargs.update({"agg_clip_C": cfg.get("agg_clip", 15.0),
                               "secagg_mode": cfg.get("secagg_mode", "ideal")})
    elif defense == "trimmed_mean":
        defense_kwargs = {"beta": cfg.get("beta", 0.3)}
    elif defense == "dp_fedavg":
        defense_kwargs = {"clip_C": cfg.get("agg_clip", 15.0),
                          "noise_sigma": cfg.get("baseline_dp_noise", 0.001)}
    elif defense == "peiotds":
        defense_kwargs = {"clip_C": cfg.get("agg_clip", 15.0),
                          "noise_sigma": cfg.get("baseline_dp_noise", 0.001),
                          "momentum": 0.9}
    elif defense == "secagg":
        defense_kwargs = {"mode": cfg.get("secagg_mode", "ideal")}
    elif defense == "fltrust":
        rng = np.random.default_rng(0)
        ridx = rng.choice(data.X_train.shape[0],
                          min(200, data.X_train.shape[0]), replace=False)
        root_data = (data.X_train[ridx], data.y_train[ridx])

    a6 = dict(a6_source=1, a6_target=0, a6_boost=cfg.get("a6_boost", 3.0))
    eval_every = cfg.get("eval_every", rounds)

    t0 = time.time()
    hist = run_defended(
        data, shards,
        defense_name=defense, defense_kwargs=defense_kwargs,
        attack_name=(None if attack == "none" else attack),
        mal_fraction=mal_fraction, n_groups=n_groups,
        attack_kwargs=attack_kwargs,
        n_rounds=rounds, batch_size=cfg.get("batch_size", 64),
        local_epochs=cfg.get("local_epochs", 2),
        local_lr=cfg.get("local_lr", 0.01), global_lr=cfg.get("global_lr", 1.0),
        device=cfg.get("device", "cpu"), eval_every=eval_every, seed=seed,
        root_data=root_data, arch=arch,
        measure_geometry=cfg.get("measure_geometry", True), **a6,
    )
    dt = time.time() - t0
    final = hist[-1]

    # detection quality is averaged over the rounds in which flagging is
    # actually active (i.e. after the calibration window).
    active = [r for r in hist if r.get("det_f1") is not None
              and r.get("calibrating") is not True]
    caps = capabilities(defense)

    row = {
        "dataset": dataset, "defense": defense, "attack": attack,
        "mal_fraction": mal_fraction, "n_groups": n_groups, "seed": seed,
        "alpha": alpha, "n_clients": n_clients, "rounds": rounds,
        "arch": arch, "scale": scale,
        "records_per_client": records_per_client,
        "train_records": int(data.X_train.shape[0]),
        "final_acc": round(final["accuracy"], 4),
        "final_f1": round(final["f1_macro"], 4),
        "final_asr": round(final.get("asr", -1), 4),
        "runtime_s": round(dt, 1),
        "det_precision": _mean(active, "det_precision"),
        "det_recall": _mean(active, "det_recall"),
        "det_f1": _mean(active, "det_f1"),
        "n_flagged": _mean(active, "n_flagged"),
        "rho_H": _round(final.get("rho_H")),
        "rho_S": _round(final.get("rho_S")),
        "sigma_H": _round(final.get("sigma_H")),
        "bias_ratio": _round(final.get("bias_ratio")),
        "mal_weight_mass": _round(final.get("mal_weight_mass")),
        "tau": _round(final.get("tau")),
        "k": defense_kwargs.get("k", ""),
        "clip_C": defense_kwargs.get("clip_C", ""),
        "agg_clip_C": defense_kwargs.get("agg_clip_C", ""),
        "gamma": defense_kwargs.get("gamma", ""),
        "t_cal": defense_kwargs.get("t_cal", ""),
        "tau_mode": defense_kwargs.get("tau_mode", ""),
        "min_cluster_size": defense_kwargs.get("min_cluster_size", ""),
        "trust_power": defense_kwargs.get("trust_power", ""),
        "noise_sigma": defense_kwargs.get("noise_sigma", ""),
        "hides_updates": caps["hides_updates"], "dp": caps["dp"],
        "sybil_aware": caps["sybil_aware"],
    }
    row.update(_privacy_row(hist))
    return row


def _privacy_row(hist):
    """Pull the accountant's budget out of the run, if the defense had one."""
    budget = next((r["privacy"] for r in reversed(hist)
                   if r.get("privacy") is not None), None)
    if budget is None:
        return {}
    return {k: v for k, v in budget.as_row().items() if k in CSV_COLUMNS}


def _mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.mean(vals)), 4) if vals else ""


def _round(v, nd=4):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) \
        else round(float(v), nd)


def build_grid(cfg):
    """Every (dataset, defense, attack, mal_fraction, seed, setting) combo."""
    return list(itertools.product(
        cfg["datasets"], cfg["defenses"], cfg["attacks"],
        cfg["mal_fractions"], cfg["seeds"],
        _as_list(cfg.get("alpha", 0.5)),
        _as_list(cfg.get("n_clients", 10)),
        _as_list(cfg.get("rounds", 30)),
        _as_list(cfg.get("arch", "mlp")),
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(RESULTS_DIR / "experiments.csv"))
    ap.add_argument("--dry-run", action="store_true",
                    help="print the grid size and the pending runs, then exit")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many completed runs (0 = no limit)")
    ap.add_argument("--shard", default="",
                    help="run only part of the grid, as i/N (e.g. 2/4). Give "
                         "each shard its own --out and concatenate afterwards; "
                         "several processes appending to one CSV would "
                         "interleave rows.")
    args = ap.parse_args()
    shard_i, shard_n = _parse_shard(args.shard)

    cfg = yaml.safe_load(open(args.config))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    combos = build_grid(cfg)
    done = load_done(out)

    pending, seen = [], set()
    for ds, dfn, atk, mf, sd, al, nc, rd, ar in combos:
        # a clean run has no malicious fraction, so it appears once per
        # mal_fraction in the product and is deduplicated here
        eff_mf = 0.0 if atk == "none" else mf
        key = _run_key(ds, dfn, atk, eff_mf, sd, al, nc, rd, ar)
        if key in done or key in seen:
            continue
        seen.add(key)
        if shard_n > 1 and (len(seen) - 1) % shard_n != shard_i:
            continue
        pending.append((key, (ds, dfn, atk, eff_mf, sd, al, nc, rd, ar)))

    logger.info("Grid: %d combinations | already done: %d | pending: %d%s",
                len(combos), len(done), len(pending),
                f" (shard {shard_i + 1}/{shard_n})" if shard_n > 1 else "")
    if args.dry_run:
        for _, c in pending[:20]:
            logger.info("  pending: %s", c)
        if len(pending) > 20:
            logger.info("  ... and %d more", len(pending) - 20)
        return

    write_header = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        completed = 0
        for i, (key, combo) in enumerate(pending, 1):
            ds, dfn, atk, mf, sd, al, nc, rd, ar = combo
            logger.info("[%d/%d] %s | %s | %s | mal=%.2f | seed=%d | "
                        "alpha=%s n=%d T=%d %s",
                        i, len(pending), ds, dfn, atk, mf, sd, al, nc, rd, ar)
            try:
                writer.writerow(run_one(cfg, ds, dfn, atk, mf, sd, al, nc, rd, ar))
                f.flush()
                completed += 1
            except Exception as e:                       # keep the sweep going
                logger.error("FAILED %s: %s", key, e)
            if args.limit and completed >= args.limit:
                logger.info("Reached --limit %d", args.limit)
                break

    logger.info("Done. Results -> %s", out)


if __name__ == "__main__":
    main()
