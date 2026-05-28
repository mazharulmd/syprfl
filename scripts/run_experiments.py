"""Experiment runner: sweep defenses x attacks x datasets x seeds.

Reads a YAML config, runs each (dataset, defense, attack, mal_fraction,
seed) combination through the defended loop, appends one row per run to
a results CSV. Resumable: skips runs already present in the CSV.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import time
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
    "alpha", "n_clients", "rounds", "scale",
    "final_acc", "final_f1", "final_asr", "runtime_s",
]


def load_done(csv_path):
    """Return set of run-keys already in the CSV (for resuming)."""
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                key = (row["dataset"], row["defense"], row["attack"],
                       row["mal_fraction"], row["seed"])
                done.add(key)
    return done


def run_one(cfg, dataset, defense, attack, mal_fraction, seed):
    set_seed(seed)
    sub = cfg.get("subsample", 2000)
    data = prepare_dataset(dataset, subsample_per_class=sub, seed=seed)

    alpha = cfg.get("alpha", 0.5)
    n_clients = cfg.get("n_clients", 10)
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
    syprfl_kw = {"k": cfg.get("k", 64), "clip_C": cfg.get("dppcc_clip", 50.0),
                 "noise_sigma": cfg.get("dppcc_noise", 0.5),
                 "gamma": cfg.get("gamma", 1.5)}
    root_data = None
    if defense == "syprfl":
        defense_kwargs = syprfl_kw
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
    return {
        "dataset": dataset, "defense": defense, "attack": attack,
        "mal_fraction": mal_fraction, "n_groups": n_groups, "seed": seed,
        "alpha": alpha, "n_clients": n_clients, "rounds": cfg.get("rounds", 30),
        "scale": scale,
        "final_acc": round(final["accuracy"], 4),
        "final_f1": round(final["f1_macro"], 4),
        "final_asr": round(final.get("asr", -1), 4),
        "runtime_s": round(dt, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(RESULTS_DIR / "experiments.csv"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    datasets = cfg["datasets"]
    defenses = cfg["defenses"]
    attacks = cfg["attacks"]
    mal_fracs = cfg["mal_fractions"]
    seeds = cfg["seeds"]

    done = load_done(out)
    write_header = not out.exists()
    f = open(out, "a", newline="")
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    if write_header:
        writer.writeheader()

    combos = list(itertools.product(datasets, defenses, attacks, mal_fracs, seeds))
    total = len(combos)
    logger.info("Total runs: %d (already done: %d)", total, len(done))

    for i, (ds, dfn, atk, mf, sd) in enumerate(combos, 1):
        # clean runs ignore mal_fraction>0 duplicates
        eff_mf = 0.0 if atk == "none" else mf
        key = (ds, dfn, atk, str(eff_mf), str(sd))
        if key in done:
            continue
        logger.info("[%d/%d] %s | %s | %s | mal=%.2f | seed=%d",
                    i, total, ds, dfn, atk, eff_mf, sd)
        try:
            row = run_one(cfg, ds, dfn, atk, eff_mf, sd)
            writer.writerow(row)
            f.flush()
            done.add(key)
        except Exception as e:
            logger.error("FAILED %s: %s", key, e)

    f.close()
    logger.info("Done. Results -> %s", out)


if __name__ == "__main__":
    main()
