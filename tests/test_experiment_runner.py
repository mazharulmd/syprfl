"""Config plumbing for the experiment and ablation runners."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_ablation import sweep_settings  # noqa: E402
from scripts.run_experiments import (  # noqa: E402
    CSV_COLUMNS,
    build_grid,
    run_one,
    syprfl_kwargs,
)
from scripts.run_experiments import (
    main as run_main,
)

REPO = Path(__file__).resolve().parents[1]


def _cfg(name):
    return yaml.safe_load(open(REPO / "configs" / name))


@pytest.mark.parametrize("name", ["smoke.yaml", "full.yaml", "headline.yaml",
                                  "scaling.yaml"])
def test_shipped_configs_build_a_grid(name):
    cfg = _cfg(name)
    grid = build_grid(cfg)
    assert len(grid) > 0
    assert all(len(combo) == 9 for combo in grid)


def test_full_config_meets_the_review_requirements():
    """n >= 50 clients and >= 5 seeds, as asked in comments 5 and 9."""
    cfg = _cfg("full.yaml")
    assert max(cfg["n_clients"] if isinstance(cfg["n_clients"], list)
               else [cfg["n_clients"]]) >= 50
    assert len(cfg["seeds"]) >= 5
    assert "foolsgold_dp" in cfg["defenses"]
    assert "A7_calibration" in cfg["attacks"]


def test_scaling_config_covers_the_claimed_regime_and_horizon():
    cfg = _cfg("scaling.yaml")
    assert set(cfg["n_clients"]) >= {10, 50, 100}
    assert 200 in cfg["rounds"]                     # comment 7
    assert set(cfg["arch"]) >= {"mlp", "cnn1d"}     # comment 6
    assert None in cfg["alpha"] and 0.1 in cfg["alpha"]


def test_list_valued_settings_join_the_sweep():
    cfg = dict(_cfg("smoke.yaml"))
    cfg.update({"n_clients": [10, 20], "arch": ["mlp", "cnn1d"]})
    base = len(build_grid(_cfg("smoke.yaml")))
    assert len(build_grid(cfg)) == base * 4


def test_ablation_sweeps_are_well_formed():
    cfg = _cfg("ablation.yaml")
    for name, sweep in cfg["sweeps"].items():
        points = list(sweep_settings(sweep))
        assert len(points) >= 2, name
        for label, overrides in points:
            assert isinstance(label, str)
            assert overrides                      # non-empty override dict


def test_clip_sweep_varies_both_bounds_together():
    cfg = _cfg("ablation.yaml")
    points = dict(sweep_settings(cfg["sweeps"]["clip"]))
    for overrides in points.values():
        assert set(overrides) == {"dppcc_clip", "agg_clip"}
    assert any(o["dppcc_clip"] != o["agg_clip"] for o in points.values())


def test_epsilon_sweep_reaches_the_accountant():
    cfg = _cfg("ablation.yaml")
    base = cfg["base"]
    for _, overrides in sweep_settings(cfg["sweeps"]["epsilon"]):
        kw = syprfl_kwargs({**base, **overrides}, rounds=30)
        if overrides["target_epsilon"] is None:
            assert "target_epsilon" not in kw
        else:
            assert kw["target_epsilon"] == overrides["target_epsilon"]


def test_run_one_produces_a_complete_csv_row(tmp_path):
    cfg = _cfg("smoke.yaml")
    # long enough to clear the calibration window, so the detection
    # columns are populated rather than blank
    rounds = cfg["t_cal"] + 3
    row = run_one(cfg, "synthetic", "syprfl", "A1_consistent", 0.3, 42,
                  0.5, 8, rounds, "mlp")
    assert set(row) <= set(CSV_COLUMNS) | {"privacy"}
    for required in ("final_acc", "final_f1", "det_f1", "rho_H", "bias_ratio",
                     "dp_epsilon_total", "hides_updates"):
        assert required in row and row[required] != ""

    out = tmp_path / "rows.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerow(row)
    assert len(list(csv.DictReader(open(out)))) == 1


def test_runner_resumes_and_skips_completed_runs(tmp_path, monkeypatch, capsys):
    cfg = _cfg("smoke.yaml")
    cfg.update({"defenses": ["fedavg"], "attacks": ["none"], "rounds": 2,
                "seeds": [42]})
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "res.csv"

    argv = ["run_experiments.py", "--config", str(cfg_path), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    run_main()
    first = list(csv.DictReader(open(out)))
    assert len(first) == 1

    monkeypatch.setattr(sys, "argv", argv)
    run_main()                                   # second pass: nothing to do
    assert len(list(csv.DictReader(open(out)))) == 1


def test_shard_spec_parsing():
    from scripts.run_experiments import _parse_shard
    assert _parse_shard("") == (0, 1)
    assert _parse_shard("1/4") == (0, 4)
    assert _parse_shard("4/4") == (3, 4)
    for bad in ("0/4", "5/4", "-1/4"):
        with pytest.raises(ValueError):
            _parse_shard(bad)


def test_shards_partition_the_grid_without_overlap(tmp_path, monkeypatch):
    cfg = _cfg("smoke.yaml")
    cfg.update({"defenses": ["fedavg"], "attacks": ["none", "A1_consistent"],
                "rounds": 2, "seeds": [42, 1]})
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    rows = []
    for i in (1, 2):
        out = tmp_path / f"s{i}.csv"
        monkeypatch.setattr(sys, "argv",
                            ["run_experiments.py", "--config", str(cfg_path),
                             "--out", str(out), "--shard", f"{i}/2"])
        run_main()
        rows.append([tuple(r[k] for k in ("attack", "seed"))
                     for r in csv.DictReader(open(out))])

    assert not set(rows[0]) & set(rows[1]), "shards overlap"
    assert len(rows[0]) + len(rows[1]) == 4      # 2 attacks x 2 seeds


def test_dp_granularity_follows_the_actual_shards():
    """A stale records_per_client would silently report the wrong epsilon."""
    cfg = _cfg("smoke.yaml")
    cfg.pop("records_per_client", None)
    rounds = cfg["t_cal"] + 3
    small = run_one(cfg, "synthetic", "syprfl", "A1_consistent", 0.3, 42,
                    0.5, 20, rounds, "mlp")
    large = run_one(cfg, "synthetic", "syprfl", "A1_consistent", 0.3, 42,
                    0.5, 5, rounds, "mlp")
    # fewer clients -> bigger shards -> lower sensitivity -> smaller epsilon
    assert large["records_per_client"] > small["records_per_client"]
    assert large["dp_epsilon_total"] < small["dp_epsilon_total"]


def test_config_records_per_client_overrides_the_measurement():
    cfg = dict(_cfg("smoke.yaml"))
    cfg["records_per_client"] = None            # ask for client-level DP
    kw = syprfl_kwargs(cfg, rounds=30, records_per_client=1234)
    assert kw["records_per_client"] is None
