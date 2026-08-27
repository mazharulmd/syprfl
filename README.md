# SyPrFL — Sybil-Resilient Privacy-Preserving Federated Learning

Reference implementation accompanying the paper *SyPrFL: Sybil-Resilient
Privacy-Preserving Federated Learning via Differentially-Private Projection
Clustering*.

The revision addressing the JISAS major-revision review is documented in
[`docs/REVIEWER_RESPONSE.md`](docs/REVIEWER_RESPONSE.md), which maps every
reviewer comment to the code that answers it — and lists the places where
running the numbers contradicts the current text.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Tests

The automated suite runs offline against a synthetic IoT-IDS-shaped
fixture, so it needs no dataset download:

```bash
pytest tests -q
```

`tests/manual/` holds the original stage diagnostics, which do need the real
datasets; see the README there.

## Datasets

Sources, expected directory layout and the full run plan are in
[`docs/RUNBOOK.md`](docs/RUNBOOK.md).

```bash
bash scripts/download_nbaiot.sh
python scripts/verify_all_datasets.py     # check the layout before any grid
```

`prepare_dataset("nbaiot" | "toniot" | "botiot")` loads, splits, scales and
caches each one. `prepare_dataset("synthetic")` generates the offline
fixture instead.

## Running experiments

```bash
python scripts/run_experiments.py --config configs/smoke.yaml   # offline, ~1 min
python scripts/run_experiments.py --config configs/full.yaml --dry-run
python scripts/run_experiments.py --config configs/headline.yaml
```

| Config | What it is |
|--------|------------|
| `smoke.yaml` | tiny offline grid on the synthetic backend; validates the pipeline |
| `headline.yaml` | main comparison table: 3 datasets, 13 defenses, 8 attack settings, 5 seeds, n=50 |
| `full.yaml` | the above at two malicious fractions |
| `scaling.yaml` | n ∈ {10,20,50,100}, arch ∈ {mlp,cnn1d,gru}, T ∈ {30,200}, α ∈ {IID,1.0,0.5,0.1} |
| `ablation.yaml` | base setting plus single-knob sweeps, used by `run_ablation.py` |
| `privacy_scale.yaml` | full Section 8.1 preprocessing (5e5 records), key defenses only — the run the headline epsilon should be quoted from |

`alpha`, `n_clients`, `rounds` and `arch` may each be a list, in which case
they join the sweep. Runs are keyed and resumable: rerunning skips whatever
is already in the CSV. Both runners take `--shard i/N` to split a grid
across processes — give each shard its own `--out` and concatenate after.

```bash
python scripts/run_ablation.py --sweep k          # projection dimension
python scripts/run_ablation.py --sweep epsilon    # DP budget
python scripts/run_ablation.py --sweep clip       # the two clipping bounds
python scripts/run_ablation.py --sweep t_cal      # calibration window
python scripts/run_ablation.py --sweep tau_mode   # baseline statistic
python scripts/run_ablation.py --sweep all --dry-run
```

## Analysis artefacts

```bash
python scripts/estimate_bounds.py          # rho_H, rho_S, Theorem 2/3 constants
python scripts/privacy_budget_report.py    # epsilon under each DP convention
python scripts/measure_overhead.py         # Table 7, measured
python scripts/worked_example_secagg.py    # the Section 6.3 numerical example
python scripts/make_tables.py              # tables + claims.txt rank checks
python scripts/make_figures.py             # figures
```

`results/tables/claims.txt` is worth reading before writing any superlative
into the paper: it prints where each defense actually ranks, per dataset,
attack and metric.

## Layout

```
syprfl/
  analysis/    Section 7 bounds (kappa, FP/FN, empirical bias), overhead model
  attacks/     A1-A7, including the calibration-window attack A7
  data/        the three IoT-IDS loaders, Dirichlet/IID partitioning, synthetic fixture
  defenses/    FedAvg, Krum, Multi-Krum, Median, Trimmed Mean, FLTrust,
               FoolsGold, FoolsGold+DP (2 variants), SecAgg, DP-FedAvg,
               PEIoT-DS, DP-PCC + SyPrFL
  fl/          client, server, defended round loop with per-round diagnostics
  models/      MLP, 1-D CNN, GRU, behind build_model(arch, ...)
  privacy/     RDP accountant: sigma <-> (eps, delta), sensitivity conventions
configs/       experiment grids and ablation sweeps
scripts/       runners and analysis entry points
tests/         offline pytest suite; tests/manual/ needs the real datasets
docs/          reviewer-comment mapping
```

## What each defense provides

Generated from `syprfl.defenses.registry.DEFENSE_CAPABILITIES` (which is
also what `make_tables.py --capabilities` renders):

| Defense | Hides updates | DP | Sybil-aware |
|---------|:---:|:---:|:---:|
| FedAvg, Krum, Multi-Krum, Median, Trimmed Mean, FLTrust | – | – | – |
| FoolsGold | – | – | ✓ |
| SecAgg | ✓ | – | – |
| DP-FedAvg, PEIoT-DS | – | ✓ | – |
| FoolsGold+DP | – | ✓ | ✓ |
| FoolsGold+DP (projection) † | ✓ | ✓ | ✓ |
| **SyPrFL** † | ✓ | ✓ | ✓ |

† introduced in this work. "Hides updates" means mask-based secure
aggregation: the server never sees an individual update. DP noise on the
*output* does not qualify — it leaves the inputs in the clear.
