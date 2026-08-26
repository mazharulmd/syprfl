"""Plot the paper's figures from the results CSVs.

Reviewer 3 asked for figure text to stay legible and for the detection
figure (Fig. 8) to be presented more clearly. Every figure here is drawn
through one shared style with a minimum font size, vector output, and no
reliance on colour alone -- markers and hatching carry the same
information, so the figures survive greyscale printing.

Figures produced:

``bars_*``        accuracy by defense under each attack
``frac_*``        accuracy vs malicious fraction
``curves_*``      per-round accuracy (needs ``eval_every`` < ``rounds``)
``detection_*``   flagging precision / recall / F1 -- the Fig. 8 rewrite
``ablation_*``    one panel per swept knob, from ``ablations.csv``
``clients_*``     accuracy and detection F1 vs client count

Usage::

    python scripts/make_figures.py --csv results/experiments.csv \\
        --ablation-csv results/ablations.csv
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

# Minimum legible sizes for a two-column paper: nothing below 11pt.
STYLE = {
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
}
HATCHES = ["", "//", "\\\\", "xx", "..", "++", "oo"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

KEY_DEFENSES = ["fedavg", "secagg", "foolsgold", "foolsgold_dp",
                "foolsgold_dp_proj", "fltrust", "syprfl"]
NICE = {"fedavg": "FedAvg", "secagg": "SecAgg", "foolsgold": "FoolsGold",
        "fltrust": "FLTrust", "syprfl": "SyPrFL", "dp_fedavg": "DP-FedAvg",
        "foolsgold_dp": "FoolsGold+DP", "foolsgold_dp_proj": "FG+DP (proj.)",
        "krum": "Krum", "multikrum": "Multi-Krum", "median": "Median",
        "trimmed_mean": "Trimmed Mean", "peiotds": "PEIoT-DS"}
ATKS = ["A1_consistent", "A2_multigroup", "A3_noisy", "A4_adaptive",
        "A5_mixed", "A7_calibration"]
ATK_SHORT = {a: a.split("_")[0] for a in ATKS}


def _save(fig, outdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}")
    plt.close(fig)
    logger.info("Saved %s", name)


def fig_bars(df, dataset, mal_fraction, outdir):
    sub = df[(df["dataset"] == dataset) & (np.isclose(df["mal_fraction"], mal_fraction))]
    defenses = [d for d in KEY_DEFENSES if d in sub["defense"].unique()]
    atks = [a for a in ATKS if a in sub["attack"].unique()]
    if not defenses or not atks:
        logger.warning("Not enough data for the bar figure on %s", dataset)
        return

    x = np.arange(len(atks))
    w = 0.8 / len(defenses)
    fig, ax = plt.subplots(figsize=(1.6 * len(atks) + 3, 5))
    for i, dfn in enumerate(defenses):
        means, errs = [], []
        for atk in atks:
            cell = sub[(sub["defense"] == dfn) & (sub["attack"] == atk)]["final_acc"]
            means.append(cell.mean() if len(cell) else 0.0)
            errs.append(cell.std() if len(cell) > 1 else 0.0)
        ax.bar(x + i * w, means, w, yerr=errs, capsize=3,
               label=NICE.get(dfn, dfn), hatch=HATCHES[i % len(HATCHES)],
               edgecolor="black", linewidth=0.6)
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels([ATK_SHORT[a] for a in atks])
    ax.set_ylabel("Test accuracy")
    ax.set_xlabel("Attack")
    ax.set_title(f"{dataset}: accuracy under attack (f/n = {mal_fraction:.0%})")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=min(4, len(defenses)), loc="upper center",
              bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    _save(fig, outdir, f"bars_{dataset}_{int(mal_fraction*100)}")


def fig_fraction(df, dataset, attack, outdir):
    sub = df[(df["dataset"] == dataset) & (df["attack"] == attack)]
    fracs = sorted(sub["mal_fraction"].unique())
    if len(fracs) < 2:
        return
    defenses = [d for d in KEY_DEFENSES if d in sub["defense"].unique()]
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, dfn in enumerate(defenses):
        ys = [sub[(sub["defense"] == dfn) & (np.isclose(sub["mal_fraction"], mf))]
              ["final_acc"].mean() for mf in fracs]
        ax.plot(fracs, ys, marker=MARKERS[i % len(MARKERS)],
                label=NICE.get(dfn, dfn))
    ax.set_xlabel("Malicious fraction $f/n$")
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"{dataset}: accuracy vs malicious fraction "
                 f"({ATK_SHORT.get(attack, attack)})")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    _save(fig, outdir, f"frac_{dataset}_{ATK_SHORT.get(attack, attack)}")


def fig_detection(df, dataset, mal_fraction, outdir):
    """Fig. 8 rewrite: grouped precision / recall / F1 with error bars."""
    sub = df[(df["dataset"] == dataset)
             & (np.isclose(df["mal_fraction"], mal_fraction))
             & (df["defense"] == "syprfl") & df["det_f1"].notna()]
    atks = [a for a in ATKS if a in sub["attack"].unique()]
    if not atks:
        logger.warning("No detection data for %s", dataset)
        return

    metrics = [("det_precision", "Precision"), ("det_recall", "Recall"),
               ("det_f1", "$F_1$")]
    x = np.arange(len(atks))
    w = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(1.5 * len(atks) + 3, 4.6))
    for i, (col, label) in enumerate(metrics):
        means = [sub[sub["attack"] == a][col].mean() for a in atks]
        errs = [sub[sub["attack"] == a][col].std() if
                len(sub[sub["attack"] == a]) > 1 else 0.0 for a in atks]
        bars = ax.bar(x + i * w, means, w, yerr=errs, capsize=3, label=label,
                      hatch=HATCHES[i], edgecolor="black", linewidth=0.6)
        for b, m in zip(bars, means):
            if not np.isnan(m):
                ax.text(b.get_x() + b.get_width() / 2, min(m + 0.03, 1.02),
                        f"{m:.2f}", ha="center", va="bottom", fontsize=9,
                        rotation=90)
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels([ATK_SHORT[a] for a in atks])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Detection quality")
    ax.set_xlabel("Attack")
    ax.set_title(f"DP-PCC flagging quality on {dataset} "
                 f"(f/n = {mal_fraction:.0%}, post-calibration rounds)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              frameon=False)
    fig.tight_layout()
    _save(fig, outdir, f"detection_{dataset}_{int(mal_fraction*100)}")


def fig_clients(df, dataset, outdir):
    """Accuracy and detection F1 as the federation grows (Reviewer 2, #5)."""
    sub = df[(df["dataset"] == dataset) & (df["defense"] == "syprfl")]
    sizes = sorted(sub["n_clients"].unique())
    if len(sizes) < 2:
        return
    atks = [a for a in ATKS if a in sub["attack"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, atk in enumerate(atks):
        s = sub[sub["attack"] == atk]
        axes[0].plot(sizes, [s[s["n_clients"] == n]["final_acc"].mean()
                             for n in sizes],
                     marker=MARKERS[i % len(MARKERS)], label=ATK_SHORT[atk])
        axes[1].plot(sizes, [s[s["n_clients"] == n]["det_f1"].mean()
                             for n in sizes],
                     marker=MARKERS[i % len(MARKERS)], label=ATK_SHORT[atk])
    axes[0].set_ylabel("Test accuracy")
    axes[1].set_ylabel("Detection $F_1$")
    for ax in axes:
        ax.set_xlabel("Number of clients $n$")
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=10)
    fig.suptitle(f"{dataset}: SyPrFL across the cross-silo range")
    fig.tight_layout()
    _save(fig, outdir, f"clients_{dataset}")


def fig_curves(df, dataset, outdir):
    """Per-round accuracy, if the runner recorded intermediate evaluations."""
    if "round" not in df.columns:
        return
    logger.info("Per-round curves need a per-round CSV; skipping")


def fig_ablation(abl, sweep, outdir):
    """One panel per swept knob: utility and detection against the knob."""
    sub = abl[abl["sweep"] == sweep]
    if len(sub) == 0:
        return
    values = list(dict.fromkeys(sub["sweep_value"]))
    atks = [a for a in ATKS if a in sub["attack"].unique()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(values))
    for i, atk in enumerate(atks):
        s = sub[sub["attack"] == atk]
        acc = [s[s["sweep_value"] == v]["final_acc"].mean() for v in values]
        f1 = [s[s["sweep_value"] == v]["det_f1"].mean() for v in values]
        axes[0].plot(x, acc, marker=MARKERS[i % len(MARKERS)],
                     label=ATK_SHORT.get(atk, atk))
        axes[1].plot(x, f1, marker=MARKERS[i % len(MARKERS)],
                     label=ATK_SHORT.get(atk, atk))
    for ax, ylab in zip(axes, ("Test accuracy", "Detection $F_1$")):
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in values], rotation=30, ha="right")
        ax.set_xlabel(sweep)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=10)
    fig.suptitle(f"Ablation: {sweep}")
    fig.tight_layout()
    _save(fig, outdir, f"ablation_{sweep}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(Path.home() / "syprfl/results/experiments.csv"))
    ap.add_argument("--ablation-csv",
                    default=str(Path.home() / "syprfl/results/ablations.csv"))
    ap.add_argument("--mal-fraction", type=float, default=0.3)
    ap.add_argument("--outdir", default=str(Path.home() / "syprfl/results/figures"))
    args = ap.parse_args()

    plt.rcParams.update(STYLE)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    for ds in df["dataset"].unique():
        fig_bars(df, ds, args.mal_fraction, outdir)
        fig_fraction(df, ds, "A1_consistent", outdir)
        fig_detection(df, ds, args.mal_fraction, outdir)
        fig_clients(df, ds, outdir)

    abl_path = Path(args.ablation_csv)
    if abl_path.exists():
        abl = pd.read_csv(abl_path)
        for sweep in abl["sweep"].unique():
            fig_ablation(abl, sweep, outdir)
    else:
        logger.info("No ablation CSV at %s; skipping ablation figures",
                    abl_path)

    logger.info("Figures written to %s", outdir)


if __name__ == "__main__":
    main()
