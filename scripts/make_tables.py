"""Build paper tables from the experiments CSV.

Produces, per dataset, a defense x attack matrix of mean accuracy
(+/- std across seeds), plus a separate ASR table for A6. Outputs both
human-readable text and LaTeX (booktabs) for direct paper inclusion.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

ATTACK_ORDER = ["none", "A1_consistent", "A2_multigroup", "A3_noisy",
                "A4_adaptive", "A5_mixed", "A6_backdoor"]
ATTACK_SHORT = {"none": "Clean", "A1_consistent": "A1", "A2_multigroup": "A2",
                "A3_noisy": "A3", "A4_adaptive": "A4", "A5_mixed": "A5",
                "A6_backdoor": "A6"}
DEFENSE_ORDER = ["fedavg", "krum", "multikrum", "median", "trimmed_mean",
                 "secagg", "dp_fedavg", "peiotds", "fltrust", "foolsgold", "syprfl"]
DEFENSE_NICE = {"fedavg": "FedAvg", "krum": "Krum", "multikrum": "Multi-Krum",
                "median": "Median", "trimmed_mean": "Trimmed Mean",
                "secagg": "SecAgg", "dp_fedavg": "DP-FedAvg", "peiotds": "PEIoT-DS",
                "fltrust": "FLTrust", "foolsgold": "FoolsGold", "syprfl": "SyPrFL"}


def acc_matrix(df, dataset, mal_fraction):
    sub = df[(df["dataset"] == dataset)]
    # clean uses mal_fraction 0; attacks use the requested fraction
    rows = []
    defenses = [d for d in DEFENSE_ORDER if d in sub["defense"].unique()]
    attacks = [a for a in ATTACK_ORDER if a in sub["attack"].unique()]
    for dfn in defenses:
        row = {"defense": DEFENSE_NICE.get(dfn, dfn)}
        for atk in attacks:
            mf = 0.0 if atk == "none" else mal_fraction
            cell = sub[(sub["defense"] == dfn) & (sub["attack"] == atk)
                       & (np.isclose(sub["mal_fraction"], mf))]
            if len(cell) == 0:
                row[ATTACK_SHORT[atk]] = "--"
            else:
                m = cell["final_acc"].mean()
                s = cell["final_acc"].std()
                row[ATTACK_SHORT[atk]] = f"{m:.3f}" + (f"±{s:.3f}" if len(cell) > 1 else "")
        rows.append(row)
    return pd.DataFrame(rows)


def to_latex(mat, dataset, mal_fraction):
    cols = list(mat.columns)
    header = " & ".join(["Defense"] + cols[1:]) + " \\\\"
    lines = [
        "\\begin{table}[t]", "\\centering",
        f"\\caption{{Test accuracy on {dataset} under each attack "
        f"(mal.\\ fraction {mal_fraction:.0%}, mean$\\pm$std over seeds). "
        f"Higher is better; SyPrFL is the only privacy-preserving method "
        f"that retains Sybil resilience.}}",
        f"\\label{{tab:results-{dataset}-{int(mal_fraction*100)}}}",
        "\\footnotesize", "\\begin{tabular}{l" + "c" * (len(cols) - 1) + "}",
        "\\toprule", header, "\\midrule",
    ]
    for _, r in mat.iterrows():
        lines.append(" & ".join(str(r[c]) for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def asr_table(df, mal_fraction):
    sub = df[(df["attack"] == "A6_backdoor")
             & (np.isclose(df["mal_fraction"], mal_fraction))]
    if len(sub) == 0 or (sub["final_asr"] < 0).all():
        return None
    piv = sub.pivot_table(index="defense", columns="dataset",
                          values="final_asr", aggfunc="mean")
    return piv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(Path.home() / "syprfl/results/experiments.csv"))
    ap.add_argument("--mal-fraction", type=float, default=0.3)
    ap.add_argument("--outdir", default=str(Path.home() / "syprfl/results/tables"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    for dataset in df["dataset"].unique():
        mat = acc_matrix(df, dataset, args.mal_fraction)
        logger.info("\n=== %s (mal=%.0f%%) ===\n%s",
                    dataset, args.mal_fraction * 100, mat.to_string(index=False))
        (outdir / f"acc_{dataset}_{int(args.mal_fraction*100)}.txt").write_text(
            mat.to_string(index=False))
        (outdir / f"acc_{dataset}_{int(args.mal_fraction*100)}.tex").write_text(
            to_latex(mat, dataset, args.mal_fraction))

    asr = asr_table(df, args.mal_fraction)
    if asr is not None:
        logger.info("\n=== A6 ASR (mal=%.0f%%) ===\n%s",
                    args.mal_fraction * 100, asr.to_string())
        asr.to_csv(outdir / f"asr_{int(args.mal_fraction*100)}.csv")

    logger.info("Tables written to %s", outdir)


if __name__ == "__main__":
    main()
