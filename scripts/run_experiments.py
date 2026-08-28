"""Experiment runner: sweep defenses x attacks x datasets x seeds.

Reads a YAML config, runs each (dataset, defense, attack, mal_fraction,
seed, n_clients, alpha, k) combination through the defended loop, appends
one row per run to a results CSV. Resumable: skips runs already present in
the CSV.

n_clients / alpha / k / noise_sigma may each be given as a scalar (one
value, the old behaviour) or a list (swept as an extra grid axis), which is
what the n=50, k-ablation and alpha=0.1 configs use.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet, partition_iid
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.logging import get_logger
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)

RESULTS_DIR = Path.home() / "syprfl" / "results"
CSV_COLUMNS = [
    "dataset", "defense", "attack", "mal_fraction", "n_groups", "seed",
    "alpha", "n_clients", "rounds", "scale", "k", "noise_sigma", "epsilon",
    "final_acc", "final_f1", "final_asr",
    "det_precision", "det_precision_sd",
    "det_recall", "det_recall_sd",
    "det_f1", "det_f1_sd",
    "runtime_s",
]

# Axes that identify a unique run. Anything not in here must be constant
# across a single output CSV or rows will collide on resume.
KEY_COLUMNS = ["dataset", "defense", "attack", "mal_fraction", "seed",
               "n_clients", "alpha", "k", "noise_sigma"]


def _as_list(cfg, key, default):
    """Read a config value that may be a scalar or a list; always return a list."""
    v = cfg.get(key, default)
    return v if isinstance(v, list) else [v]


def _key(row):
    """Resume key for a result row (or a dict of the same fields)."""
    return tuple(str(row[c]) for c in KEY_COLUMNS)


def load_done(csv_path):
    """Return set of run-keys already in the CSV (for resuming)."""
    done = set()
    if not csv_path.exists():
        return done
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            # tolerate CSVs written before the newer axes existed
            filled = {c: row.get(c, "") or "" for c in KEY_COLUMNS}
            done.add(tuple(str(filled[c]) for c in KEY_COLUMNS))
    return done


def run_one(cfg, dataset, defense, attack, mal_fraction, seed,
            n_clients, alpha, k, noise_sigma):
    set_seed(seed)
    sub = cfg.get("subsample", 2000)
    data = prepare_dataset(dataset, subsample_per_class=sub, seed=seed)

    if alpha is None:
        shards = partition_iid(data.X_train.shape[0], n_clients, seed=seed)
    else:
        shards = partition_dirichlet(data.y_train, n_clients, alpha=alpha, seed=seed)

    # attack config
    n_groups = 1
    attack_kwargs = {}
    scale = cfg.get("scale", 2.0)
    if attack and attack != "none":
        if attack == "A2_multigroup":
            n_groups = 3
        if attack == "A5_mixed":
            n_groups = 2
        if attack in ("A1_consistent", "A2_multigroup", "A3_noisy",
                      "A4_adaptive", "A5_mixed"):
            attack_kwargs["scale"] = scale
        if attack == "A4_adaptive":
            attack_kwargs["spread"] = cfg.get("a4_spread", 6.0)

    # defense config
    defense_kwargs = {}
    root_data = None
    if defense == "syprfl":
        defense_kwargs = {"k": k, "clip_C": cfg.get("dppcc_clip", 50.0),
                          "noise_sigma": noise_sigma,
                          "gamma": cfg.get("gamma", 1.5)}
    elif defense == "trimmed_mean":
        defense_kwargs = {"beta": cfg.get("beta", 0.3)}
    elif defense == "dp_fedavg":
        defense_kwargs = {"clip_C": 15.0, "noise_sigma": 0.001}
    elif defense == "peiotds":
        defense_kwargs = {"clip_C": 15.0, "noise_sigma": 0.001, "momentum": 0.9}
    elif defense == "fltrust":
        import numpy as np
        rng = np.random.default_rng(0)
        ridx = rng.choice(data.X_train.shape[0], 200, replace=False)
        root_data = (data.X_train[ridx], data.y_train[ridx])

    a6 = dict(a6_source=1, a6_target=0, a6_boost=cfg.get("a6_boost", 3.0))

    t0 = time.time()
    hist = run_defended(
        data, shards,
        defense_name=defense, defense_kwargs=defense_kwargs,
        attack_name=(None if attack == "none" else attack),
        mal_fraction=mal_fraction, n_groups=n_groups, attack_kwargs=attack_kwargs,
        n_rounds=cfg.get("rounds", 30), batch_size=64, local_epochs=2,
        local_lr=0.01, global_lr=1.0, device="cpu",
        eval_every=cfg.get("rounds", 30), seed=seed,
        root_data=root_data, **a6,
    )
    dt = time.time() - t0
    final = hist[-1]

    def r(x, nd=4):
        return None if x is None else round(float(x), nd)

    return {
        "dataset": dataset, "defense": defense, "attack": attack,
        "mal_fraction": mal_fraction, "n_groups": n_groups, "seed": seed,
        "alpha": alpha, "n_clients": n_clients, "rounds": cfg.get("rounds", 30),
        "scale": scale, "k": k, "noise_sigma": noise_sigma,
        "epsilon": cfg.get("epsilon", ""),
        "final_acc": r(final["accuracy"]),
        "final_f1": r(final["f1_macro"]),
        "final_asr": r(final.get("asr", -1)),
        "det_precision": r(final.get("det_precision")),
        "det_precision_sd": r(final.get("det_precision_sd")),
        "det_recall": r(final.get("det_recall")),
        "det_recall_sd": r(final.get("det_recall_sd")),
        "det_f1": r(final.get("det_f1")),
        "det_f1_sd": r(final.get("det_f1_sd")),
        "runtime_s": round(dt, 1),
    }


def _worker(args):
    """Process-pool entry point. One BLAS thread each so N workers don't thrash."""
    import torch
    torch.set_num_threads(1)
    cfg, combo = args
    try:
        return run_one(cfg, *combo), None
    except Exception as e:  # noqa: BLE001 - reported per-run, grid continues
        import traceback
        return None, f"{combo}: {e}\n{traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(RESULTS_DIR / "experiments.csv"))
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes (default 1 = serial, as before)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    combos = []
    for (ds, dfn, atk, mf, sd, nc, al, kk, ns) in itertools.product(
        cfg["datasets"], cfg["defenses"], cfg["attacks"],
        cfg["mal_fractions"], cfg["seeds"],
        _as_list(cfg, "n_clients", 10), _as_list(cfg, "alpha", 0.5),
        _as_list(cfg, "k", 64), _as_list(cfg, "dppcc_noise", 0.5),
    ):
        # clean runs ignore mal_fraction>0 duplicates
        eff_mf = 0.0 if atk == "none" else mf
        combos.append((ds, dfn, atk, eff_mf, sd, nc, al, kk, ns))
    # de-duplicate the collapsed 'none' rows
    combos = list(dict.fromkeys(combos))

    done = load_done(out)
    pending = [c for c in combos
               if _key(dict(zip(KEY_COLUMNS, c))) not in done]

    logger.info("Total runs: %d (already done: %d, pending: %d, workers: %d)",
                len(combos), len(combos) - len(pending), len(pending), args.workers)

    write_header = not out.exists()
    f = open(out, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    if write_header:
        writer.writeheader()

    t_start = time.time()
    n_ok = n_fail = 0

    def _record(row, err):
        nonlocal n_ok, n_fail
        if err:
            n_fail += 1
            logger.error("FAILED %s", err.splitlines()[0])
        else:
            n_ok += 1
            writer.writerow(row)
            f.flush()
            logger.info("[%d/%d] %s | %s | %s | mal=%s n=%s a=%s k=%s -> acc=%.4f",
                        n_ok + n_fail, len(pending), row["dataset"], row["defense"],
                        row["attack"], row["mal_fraction"], row["n_clients"],
                        row["alpha"], row["k"], row["final_acc"])

    if args.workers <= 1:
        for combo in pending:
            _record(*_worker((cfg, combo)))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker, (cfg, c)) for c in pending]
            for fut in as_completed(futs):
                _record(*fut.result())

    f.close()
    logger.info("Done in %.1f min: %d ok, %d failed -> %s",
                (time.time() - t_start) / 60, n_ok, n_fail, out)


if __name__ == "__main__":
    main()
