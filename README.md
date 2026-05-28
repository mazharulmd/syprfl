# SyPrFL — Sybil-Resilient Privacy-Preserving Federated Learning

Reference implementation accompanying the paper.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Datasets

Download with:

```bash
bash scripts/download_nbaiot.sh
python scripts/preprocess_nbaiot.py
```

## Run a smoke test

```bash
python scripts/smoke_test_data.py
```
# syprfl
