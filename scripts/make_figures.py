"""Plot headline figures from the experiments CSV.

Fig 1: grouped bar - accuracy by defense under each attack (one dataset).
Fig 2: accuracy vs malicious fraction (line plot, key defenses).
Saves PNG + PDF for the paper.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

KEY_DEFENSES = ["fedavg", "secagg", "foolsgold", "fltrust", "syprfl"]
NICE = {"fedavg": "FedAvg", "secagg": "SecAgg", "foolsgold": "FoolsGold",
        "fltrust": "FLTrust", "syprfl": "SyPrFL", "dp_fedavg": "DP-FedAvg"}
ATKS = ["A1_consistent", "A2_multigroup", "A3_noisy", "A5_mixed"]


def fig_bars(df, dataset, mal_fraction, outdir):
    sub = df[(df["dataset"] == dataset) & (np.isclose(df["mal_fraction"], mal_fraction))]
    defenses = [d for d in KEY_DEFENSES if d in sub["defense"].unique()]
    atks = [a for a in ATKS if a in sub["attack"].unique()]
    if not defenses or not atks:
        logger.warning("Not enough data for bar fig on %s", dataset)
        return

    x = np.arange(len(atks))
    w = 0.8 / len(defenses)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, dfn in enumerate(defenses):
        vals = []
        for atk in atks:
            cell = sub[(sub["defense"] == dfn) & (sub["attack"] == atk)]
            vals.append(cell["final_acc"].mean() if len(cell) else 0)
        ax.bar(x + i * w, vals, w, label=NICE.get(dfn, dfn))
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels([a.split("_")[0] for a in atks])
    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Attack")
    ax.set_title(f"{dataset}: accuracy under attack (mal={mal_fraction:.0%})")
    ax.legend(ncol=len(defenses), fontsize=8, loc="lower center")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"bars_{dataset}_{int(mal_fraction*100)}.{ext}", dpi=150)
    plt.close(fig)
    logger.info("Saved bar fig for %s", dataset)


def fig_fraction(df, dataset, attack, outdir):
    sub = df[(df["dataset"] == dataset) & (df["attack"] == attack)]
    fracs = sorted(sub["mal_fraction"].unique())
    if len(fracs) < 2:
        logger.warning("Need >=2 mal_fractions for line fig; have %s", fracs)
        return
    defenses = [d for d in KEY_DEFENSES if d in sub["defense"].unique()]
    fig, ax = plt.subplots(figsize=(7, 5))
    for dfn in defenses:
        ys = []
        for mf in fracs:
            cell = sub[(sub["defense"] == dfn) & (np.isclose(sub["mal_fraction"], mf))]
            ys.append(cell["final_acc"].mean() if len(cell) else np.nan)
        ax.plot(fracs, ys, marker="o", label=NICE.get(dfn, dfn))
    ax.set_xlabel("Malicious fraction")
    ax.set_ylabel("Test Accuracy")
    ax.set_title(f"{dataset}: accuracy vs malicious fraction ({attack.split('_')[0]})")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"frac_{dataset}_{attack.split('_')[0]}.{ext}", dpi=150)
    plt.close(fig)
    logger.info("Saved fraction fig for %s", dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(Path.home() / "syprfl/results/experiments.csv"))
    ap.add_argument("--mal-fraction", type=float, default=0.3)
    ap.add_argument("--outdir", default=str(Path.home() / "syprfl/results/figures"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    for ds in df["dataset"].unique():
        fig_bars(df, ds, args.mal_fraction, outdir)
        fig_fraction(df, ds, "A1_consistent", outdir)

    logger.info("Figures written to %s", outdir)


if __name__ == "__main__":
    main()
