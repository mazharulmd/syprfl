# Manual diagnostic scripts

These are the original stage-by-stage diagnostic runs. They are **not**
pytest tests: each is a `main()` that trains on a real IoT-IDS dataset and
prints a comparison, so they need the datasets downloaded and take minutes
to run.

```bash
python tests/manual/test_defenses.py      # robust baselines under A1
python tests/manual/test_dppcc.py         # does DP-PCC flag the Sybils?
python tests/manual/diag_foolsgold.py     # FoolsGold weight diagnostics
```

The automated suite lives one directory up and runs offline against the
synthetic backend:

```bash
pytest tests -q
```
