# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reference implementation for a paper on **SyPrFL**: a Sybil-resilient, privacy-preserving
aggregator for federated learning on IoT intrusion-detection traffic. The repo trains an MLP
classifier via FL across three IoT-IDS datasets (N-BaIoT, TON-IoT, Bot-IoT), simulates
coordinated Sybil/Byzantine attacks (A1-A6), and benchmarks 11 aggregation defenses (including
SyPrFL) against them.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Data

Datasets download to and are cached under `~/syprfl/...` (see "Home-directory data convention"
below), independent of where the repo is checked out.

```bash
bash scripts/download_nbaiot.sh          # N-BaIoT from UCI
bash scripts/download_iot_datasets.sh    # TON-IoT / Bot-IoT (Kaggle fallback, see script output)
python scripts/smoke_test_data.py        # sanity-check the N-BaIoT loader
python scripts/smoke_test_iot.py         # sanity-check TON-IoT / Bot-IoT loaders
python scripts/verify_all_datasets.py    # verify all three are loadable
```

`syprfl.data.prepare.prepare_dataset(name)` is the single entry point all FL code uses to get
train/test tensors — it loads the raw dataset once, stratified-splits, `StandardScaler`-fits on
train only, and caches the result as an `.npz` (keyed by dataset name, subsample size, and seed)
so repeat runs skip re-processing.

## Common commands

```bash
# unit tests
pytest                                   # whole suite
pytest tests/test_syprfl.py              # one file
pytest tests/test_syprfl.py::test_name -v # one test

# lint
ruff check .

# single FedAvg run (no attack, no defense) — quick end-to-end check
python scripts/run_fedavg.py --rounds 30 --clients 10

# centralized (non-federated) baseline
python scripts/train_centralized.py --epochs 30

# one attack vs. FedAvg, to validate an attack in isolation
python scripts/validate_attacks.py --dataset nbaiot --mal-fraction 0.3

# full defense x attack x dataset x seed grid, resumable (skips rows already in --out)
python scripts/run_experiments.py --config configs/smoke.yaml   # tiny grid, sanity check first
python scripts/run_experiments.py --config configs/full.yaml    # paper-scale grid

# turn results CSV into paper tables/figures
python scripts/make_tables.py --csv <path/to/experiments.csv>
python scripts/make_figures.py --csv <path/to/experiments.csv>
```

## Architecture

### Pipeline shape

```
raw CSVs -> syprfl/data/{nbaiot,toniot,botiot}.py (per-dataset loader, unifies to X,y)
         -> syprfl/data/prepare.py: prepare_dataset() (split, scale, cache .npz)
         -> syprfl/data/partition.py: partition_iid() / partition_dirichlet()  (client shards)
         -> syprfl/fl/{loop,attacked_loop,defended_loop}.py  (the actual FL rounds)
         -> results CSV -> scripts/make_tables.py / make_figures.py
```

Three FL loop variants exist, in increasing generality — pick the narrowest one that fits when
adding a script, but `run_defended` is what `scripts/run_experiments.py` (the main grid runner)
actually calls:
- `syprfl/fl/loop.py::run_fedavg` — plain FedAvg, no attacks, no pluggable defense.
- `syprfl/fl/attacked_loop.py::run_fedavg_attacked` — adds Sybil-group assignment + attack
  crafting on top of FedAvg only.
- `syprfl/fl/defended_loop.py::run_defended` — attacks *and* a pluggable defense aggregator;
  this is the general case and where new attack/defense wiring goes.

`Client.local_train` returns a **delta** dict (`local_params - global_params`), not raw weights —
every attack, defense, and the server itself operates on deltas. `Server.round()` /
`Server.apply_update()` add `global_lr * aggregated_delta` onto the current global state.

### Defenses: stateless vs. stateful

`syprfl/defenses/registry.py` only covers **stateless** aggregators (`fedavg`, `krum`,
`multikrum`, `median`, `trimmed_mean`, `secagg`, `dp_fedavg`) — each maps to a plain
`aggregate_fn(deltas, weights) -> delta`. It also lists `foolsgold`, `fltrust`, `peiotds`,
`syprfl` as keys but their builders raise (`_build_stateful_placeholder`): those four are
**stateful across rounds** (running history, EMA baseline, momentum buffer, or a trained root
model) and are instead branched on by name and instantiated directly inside
`defended_loop.run_defended`, which calls `.aggregate(...)` on them each round instead of using
`aggregate_fn`. Adding a new stateful defense means adding a branch there, not just a registry
entry.

### SyPrFL itself

The paper's core contribution, split across two files:
- `syprfl/defenses/dppcc.py` (DP-PCC — DP Projection Cluster Cohesion): projects each client's
  clipped delta through a shared public random matrix `Pi` (k x d), adds Gaussian noise, HDBSCAN-
  clusters the projections, and flags clusters whose cohesion falls well below an EMA baseline
  `tau` as coordinated Sybil groups. Flagged members get trust weight `1/|group|^2` (squared, not
  linear — needed because backdoors still succeed at merely-linear down-weighting).
- `syprfl/defenses/syprfl_agg.py::SyPrFL`: wraps `DPPCC.detect()` and combines its trust weights
  with the normal sample-count weights for the final aggregate.

### Attacks

`syprfl/attacks/attacks.py` defines `AttackContext` (per-craft-call info: round, global state,
group id/size, RNG) and attack classes `A1`-`A6`, registered in `ATTACK_REGISTRY` /
`build_attack()`. Sybil **group** assignment (which clients are malicious, and which coordination
group each belongs to) happens once per run in
`syprfl/fl/attacked_loop.py::assign_sybil_groups`, shared by both `attacked_loop.py` and
`defended_loop.py`.

`A4_AdaptiveProjection` is projection-*aware*: it needs the SyPrFL defense's `Pi` matrix to craft
updates that poison the aggregate while evading DP-PCC's cohesion check. `defended_loop.py` wires
`attack.projection = stateful.dppcc.Pi` only when `attack_name == "A4_adaptive"` **and**
`defense_name == "syprfl"`; for any other defense, A4 falls back to producing an undefended-style
consistent Sybil update, since it has no `Pi` to target. `A6_Backdoor` is the odd one out: it's a
model-replacement backdoor, so the actual crafting happens as *client-side data poisoning*
(`poison_client_data`, trigger-stamped features) rather than delta transformation — the loop
special-cases `is_a6` to make all group members submit the same round's boosted backdoor delta.

### Experiment grid runner

`scripts/run_experiments.py` reads a YAML config (`configs/smoke.yaml` for a fast sanity check,
`configs/full.yaml` for the paper-scale sweep) listing `datasets x defenses x attacks x
mal_fractions x seeds`, runs each combination through `run_defended`, and appends one row to the
output CSV. It's resumable: `load_done()` reads existing rows from `--out` and skips completed
`(dataset, defense, attack, mal_fraction, seed)` keys, so reruns after an interruption or partial
grid just fill in the gaps rather than redo everything.

## Home-directory data convention (read before touching paths)

Every data/results path in this codebase — `prepare_dataset`'s cache dir, `run_experiments.py`'s
default `--out`, `make_tables.py`/`make_figures.py`'s default `--csv`/`--outdir`,
`train_centralized.py`'s `--log-dir`, and the `download_*.sh` scripts' `DATA_DIR` — defaults to
**`Path.home() / "syprfl" / ...`** (i.e. `~/syprfl/data`, `~/syprfl/results`), *not* a path
relative to the repo checkout. On this machine that means `C:\Users\opc\syprfl\...`, which is a
different location from this repo at `C:\Users\opc\Desktop\syprfl`. The repo also happens to ship
its own `./data/processed` and `./results/` with pre-generated artifacts, which is a separate
location again. When running scripts or debugging "missing data"/"stale results" issues, check
which of these directories a given script actually reads/writes before assuming a repo-relative
path — pass `--out`/`--csv`/`--outdir`/`DATA_DIR` explicitly where the script supports it, or
compare against `Path.home()/"syprfl"` directly.
