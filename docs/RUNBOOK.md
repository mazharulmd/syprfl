# Runbook: producing the revision's results on your machine

Everything except the dataset-dependent numbers is already generated and in
the repo. This is the list of what you need to download, what to run, and
what to send back.

Estimated total: **~12 h** on a 4-core CPU box for the required tiers, less
if you shard across cores (every runner takes `--shard i/N`).

---

## 1. Datasets

Three datasets, all free, all used by the paper. Put the raw files exactly
where the loaders look — the paths below are what `syprfl/data/*.py`
expects, and a wrong layout is the most common failure.

Root: `~/syprfl/data/raw/` (override with `DATA_DIR` for N-BaIoT).

### N-BaIoT — **required**, the main dataset

UCI ML Repository, dataset 442 (~1 GB zipped):
<https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot>

```bash
bash scripts/download_nbaiot.sh     # wget + unzip, handles the nested archive
```

The loader auto-discovers one directory per device and expects:

```
~/syprfl/data/raw/nbaiot/
  Danmini_Doorbell/
    benign_traffic.csv
    gafgyt_attacks/{combo,junk,scan,tcp,udp}.csv
    mirai_attacks/{ack,scan,syn,udp,udpplain}.csv
  Ecobee_Thermostat/            ...
  ...  (9 devices total)
```

If the archive extracts as one folder per device with the CSVs flat inside,
move the attack CSVs into `gafgyt_attacks/` and `mirai_attacks/`
subdirectories — the class label is derived from that directory name.
10 classes (`gafgyt_tcp` and `gafgyt_udp` are merged into `gafgyt_flood`).

### TON-IoT — **required**

UNSW Canberra, the *network* subset, single file `train_test_network.csv`
(~100 MB): <https://research.unsw.edu.au/projects/toniot-datasets>
(also on Kaggle as "TON_IoT datasets"; you want
`Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv`).

```
~/syprfl/data/raw/toniot/train_test_network.csv
```

44 columns, label column `type`, 10 classes. The loader drops IP/port and
free-text columns that leak the label.

### Bot-IoT — **required**

UNSW Canberra, the CSV release:
<https://research.unsw.edu.au/projects/bot-iot-dataset>

```
~/syprfl/data/raw/botiot/data_1.csv, data_2.csv, ...
```

The **5% subset** (`data_1.csv` … `data_4.csv`, ~1 GB) is enough — the
loader streams files and stops once every class has enough rows, so the
full 74-file / 14 GB release is unnecessary. `data_names.csv` is ignored.
Label column `category`, 5 classes.

### Verify before running anything

```bash
python scripts/verify_all_datasets.py
python scripts/smoke_test_data.py
```

Both must pass. If a loader raises `FileNotFoundError`, the layout is wrong
— fix that before starting the grid, not after 10 hours.

---

## 2. Environment

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest tests -q            # 119 tests, offline, ~20 s — must pass first
```

Note: `numpy>=2` is now required (current scikit-learn / hdbscan wheels).

---

## 3. What to run

Tiers A and B are required for the revision. C and D are what turn two
reviewer comments from "addressed" into "answered well".

### Tier A — main comparison grid (required, ~10 h)

3 datasets × 13 defenses × 8 attacks × 5 seeds at n=50. This is Tables 5/6,
the ASR table, and the detection figure.

```bash
python scripts/run_experiments.py --config configs/headline.yaml --dry-run
# then, in 4 terminals (or a loop) — each shard needs its OWN --out file:
for i in 1 2 3 4; do
  python scripts/run_experiments.py --config configs/headline.yaml \
      --shard $i/4 --out results/headline_$i.csv &
done; wait
```

Resumable: rerun the same command after an interrupt and it skips completed
runs. Merge the shards when done:

```bash
python - <<'EOF'
import pandas as pd, glob
pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/headline_*.csv"))]
          ).to_csv("results/experiments.csv", index=False)
EOF
```

### Tier B — ablations (required, ~3 h)

```bash
for s in k epsilon clip t_cal tau_mode gamma; do
  python scripts/run_ablation.py --sweep $s --out results/ablations.csv
done
```

Covers Reviewer 2 comments 8, 11, 18 and Reviewer 3 on the DP budget.

### Tier C — scaling study (~6 h, strongly recommended)

Client count, architectures, T=200, and the non-IID sweep — Reviewer 2
comments 5, 6, 7 and Reviewer 3 on multiple non-IID settings. The full
product is large, so run it in pieces:

```bash
python scripts/run_experiments.py --config configs/scaling.yaml --dry-run
python scripts/run_experiments.py --config configs/scaling.yaml \
    --out results/scaling.csv --limit 300
```

### Tier D — full-data privacy run (~16 h, do this if you can)

`configs/privacy_scale.yaml` uses the paper's own Section 8.1 preprocessing
(5×10⁵ records). This matters — see the warning in §5 below.

```bash
for i in 1 2 3 4; do
  python scripts/run_experiments.py --config configs/privacy_scale.yaml \
      --shard $i/4 --out results/privacy_scale_$i.csv &
done; wait
```

### Analysis artefacts (minutes, after the runs)

```bash
python scripts/estimate_bounds.py                       # rho_H, rho_S, kappa
python scripts/make_tables.py  --csv results/experiments.csv
python scripts/make_figures.py --csv results/experiments.csv \
                               --ablation-csv results/ablations.csv
```

Already produced here, no data needed — don't rerun unless you want to:
`scripts/measure_overhead.py` (Table 7), `scripts/privacy_budget_report.py`,
`scripts/worked_example_secagg.py`.

---

## 4. What to send back

Just the CSVs and text outputs — small, and everything else regenerates
from them:

```
results/experiments.csv          Tier A (merged)
results/ablations.csv            Tier B
results/scaling.csv              Tier C
results/privacy_scale.csv        Tier D (merged)
results/bounds/bounds.csv        estimate_bounds.py
results/tables/claims.txt        the rank check
```

Zip them, or push them on a branch — `results/` is gitignored, so use
`git add -f results/*.csv`.

Also tell me: your CPU count, and the wall-clock each tier took (it goes in
the reproducibility statement).

---

## 5. Two warnings before you start

**Per-client data size drives the privacy claim.** Record-level sensitivity
is `2C/m` for `m` records per client, so at n=50 the subsample decides ε:

| subsample/class | records/client | ε (T=30) | ε (T=200) |
|---|---|---|---|
| 2,000 (old configs) | 352 | 31.8 | 127.8 |
| 5,000 (Tier A now) | 800 | 11.0 | 37.9 |
| 50,000 (Tier D, §8.1) | 8,000 | **0.81** | **2.30** |

The runner now measures `m` from the actual shards rather than trusting a
config value, so whatever you run reports its true budget. But Tier A alone
cannot support a strong ε claim — that is what Tier D is for. Quote the
budget from Tier D and the defense × attack matrix from Tier A, and say
which is which.

**The results will differ from the submitted version**, because two code
changes fix real divergences from the manuscript: the aggregation channel
is now clipped at C=15 as §8.2 states (it previously was not clipped at
all), and trust weights follow Eq. (11)'s `1/|g|` (the code used `1/|g|²`).
If the A6 backdoor ASR gets worse, that is a genuine finding, not a
regression — `--sweep trust_power` gives you the evidence to either publish
the generalized rule `1/|g|^p` or keep p=1 and report the ASR honestly.
