"""Single-knob ablations around a fixed base configuration.

Reads ``configs/ablation.yaml``, which holds a ``base`` setting and a set
of named ``sweeps``; each sweep varies exactly one knob (or one tied pair,
as with the two clipping bounds) and reruns the base grid. Rows land in a
CSV with the same schema as ``run_experiments.py`` plus the sweep name and
value, so the two can be analysed together.

Reviewer coverage:

======================  =====================================================
``--sweep k``           projection dimension; the detection bounds depend on
                        it quantitatively (comment 8)
``--sweep epsilon``     target cumulative DP budget; the accountant solves
                        for the noise scale (Reviewer 3's "budget scale ...
                        with reflection in the result")
``--sweep sigma``       the same, parameterized by raw noise scale
``--sweep clip``        the (projection, aggregation) clipping pair, i.e.
                        the rationale for C=50 vs C=15 (comment 18)
``--sweep t_cal``       length of the calibration window (comment 11)
``--sweep tau_mode``    baseline statistic, i.e. the A7 mitigation
``--sweep gamma``       tightness factor: the FP/FN trade-off
``--sweep trust_power`` the exponent in the trust weight of Eq. (11)
======================  =====================================================

Usage::

    python scripts/run_ablation.py --sweep k
    python scripts/run_ablation.py --sweep all --dry-run
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_experiments import (  # noqa: E402
    CSV_COLUMNS,
    KEY_FIELDS,
    _parse_shard,
    _run_key,
    build_grid,
    run_one,
)
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

RESULTS_DIR = Path.home() / "syprfl" / "results"
ABLATION_COLUMNS = ["sweep", "sweep_value"] + CSV_COLUMNS


def sweep_settings(sweep_cfg):
    """Yield ``(label, overrides)`` for each point of one sweep."""
    keys = sweep_cfg.get("keys") or [sweep_cfg["key"]]
    for value in sweep_cfg["values"]:
        values = value if isinstance(value, list) else [value]
        if len(values) != len(keys):
            raise ValueError(f"sweep value {value!r} does not match keys {keys}")
        yield ("|".join(str(v) for v in values), dict(zip(keys, values)))


def load_done(csv_path):
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                done.add((row.get("sweep", ""), row.get("sweep_value", ""))
                         + tuple(str(row.get(k, "")) for k in KEY_FIELDS))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ablation.yaml")
    ap.add_argument("--sweep", required=True,
                    help="sweep name from the config, or 'all'")
    ap.add_argument("--out", default=str(RESULTS_DIR / "ablations.csv"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="",
                    help="run only part of the sweep, as i/N; give each shard "
                         "its own --out and concatenate afterwards")
    args = ap.parse_args()
    shard_i, shard_n = _parse_shard(args.shard)

    cfg = yaml.safe_load(open(args.config))
    base, sweeps = cfg["base"], cfg["sweeps"]
    names = list(sweeps) if args.sweep == "all" else [args.sweep]
    for name in names:
        if name not in sweeps:
            raise SystemExit(f"unknown sweep {name!r}; have {list(sweeps)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)

    pending = []
    for name in names:
        for label, overrides in sweep_settings(sweeps[name]):
            point = {**base, **overrides}
            for combo in build_grid(point):
                ds, dfn, atk, mf, sd, al, nc, rd, ar = combo
                eff_mf = 0.0 if atk == "none" else mf
                key = (name, label) + _run_key(ds, dfn, atk, eff_mf, sd, al,
                                               nc, rd, ar)
                if key in done:
                    continue
                done.add(key)
                if shard_n > 1 and len(pending) % shard_n != shard_i:
                    continue
                pending.append((name, label, point,
                                (ds, dfn, atk, eff_mf, sd, al, nc, rd, ar)))

    logger.info("Ablation sweeps %s: %d pending runs", names, len(pending))
    if args.dry_run:
        for name, label, _, combo in pending[:20]:
            logger.info("  %s=%s -> %s", name, label, combo)
        if len(pending) > 20:
            logger.info("  ... and %d more", len(pending) - 20)
        return

    write_header = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_COLUMNS,
                                extrasaction="ignore")
        if write_header:
            writer.writeheader()
        completed = 0
        for i, (name, label, point, combo) in enumerate(pending, 1):
            logger.info("[%d/%d] sweep %s=%s | %s", i, len(pending), name,
                        label, combo)
            t0 = time.time()
            try:
                row = run_one(point, *combo)
                row.update({"sweep": name, "sweep_value": label})
                writer.writerow(row)
                f.flush()
                completed += 1
            except Exception as e:
                logger.error("FAILED %s=%s %s: %s", name, label, combo, e)
            logger.info("    (%.1fs)", time.time() - t0)
            if args.limit and completed >= args.limit:
                logger.info("Reached --limit %d", args.limit)
                break

    logger.info("Done. Ablation results -> %s", out)


if __name__ == "__main__":
    main()
