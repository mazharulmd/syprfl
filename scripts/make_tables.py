"""Build the paper's tables from the results CSV, and check the claims.

Beyond rendering the accuracy matrices, this script now *verifies* the
statements the text makes about them (Reviewer 1, comment 2; Reviewer 3
on Tables 6 and 7): for every dataset and attack it computes the ranking
of each defense and writes a ``claims.txt`` naming which method is best,
which is second-best, and where SyPrFL actually lands. If the text says
"second-best on accuracy and F1", that file is where the sentence gets
checked before it is written -- the earlier mismatch between the claim and
the table is precisely the failure mode this closes.

Outputs, per dataset and malicious fraction:

* ``acc_*.txt`` / ``acc_*.tex``  -- accuracy matrix (mean +/- std)
* ``f1_*.txt`` / ``f1_*.tex``    -- macro-F1 matrix
* ``asr_*.csv``                  -- backdoor attack success rate
* ``detection_*.txt``            -- flagging precision / recall / F1
* ``claims.txt``                 -- rank checks for every headline claim
* ``capabilities.tex``           -- the privacy/robustness capability matrix

Usage::

    python scripts/make_tables.py --csv results/experiments.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from syprfl.defenses.registry import DEFENSE_CAPABILITIES
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

ATTACK_ORDER = ["none", "A1_consistent", "A2_multigroup", "A3_noisy",
                "A4_adaptive", "A5_mixed", "A6_backdoor", "A7_calibration"]
ATTACK_SHORT = {"none": "Clean", "A1_consistent": "A1", "A2_multigroup": "A2",
                "A3_noisy": "A3", "A4_adaptive": "A4", "A5_mixed": "A5",
                "A6_backdoor": "A6", "A7_calibration": "A7"}
DEFENSE_ORDER = ["fedavg", "krum", "multikrum", "median", "trimmed_mean",
                 "secagg", "dp_fedavg", "peiotds", "fltrust", "foolsgold",
                 "foolsgold_dp", "foolsgold_dp_proj", "syprfl"]
DEFENSE_NICE = {"fedavg": "FedAvg", "krum": "Krum", "multikrum": "Multi-Krum",
                "median": "Median", "trimmed_mean": "Trimmed Mean",
                "secagg": "SecAgg", "dp_fedavg": "DP-FedAvg",
                "peiotds": "PEIoT-DS", "fltrust": "FLTrust",
                "foolsgold": "FoolsGold", "foolsgold_dp": "FoolsGold+DP",
                "foolsgold_dp_proj": "FoolsGold+DP (proj.)",
                "syprfl": "SyPrFL"}
# Introduced in this revision rather than taken from prior work; flagged in
# the capability table so it is not mistaken for a published baseline.
OURS = {"syprfl", "foolsgold_dp_proj"}


def _cells(sub, dfn, atk, mal_fraction, metric):
    mf = 0.0 if atk == "none" else mal_fraction
    return sub[(sub["defense"] == dfn) & (sub["attack"] == atk)
               & (np.isclose(sub["mal_fraction"], mf))][metric].dropna()


def metric_matrix(df, dataset, mal_fraction, metric="final_acc"):
    sub = df[df["dataset"] == dataset]
    defenses = [d for d in DEFENSE_ORDER if d in sub["defense"].unique()]
    attacks = [a for a in ATTACK_ORDER if a in sub["attack"].unique()]
    rows = []
    for dfn in defenses:
        row = {"defense": DEFENSE_NICE.get(dfn, dfn)}
        for atk in attacks:
            cell = _cells(sub, dfn, atk, mal_fraction, metric)
            if len(cell) == 0:
                row[ATTACK_SHORT[atk]] = "--"
            else:
                row[ATTACK_SHORT[atk]] = (
                    f"{cell.mean():.3f}"
                    + (f"±{cell.std():.3f}" if len(cell) > 1 else ""))
        rows.append(row)
    return pd.DataFrame(rows)


def rankings(df, dataset, mal_fraction, metric="final_acc"):
    """Per-attack ranking of the defenses, highest metric first."""
    sub = df[df["dataset"] == dataset]
    defenses = [d for d in DEFENSE_ORDER if d in sub["defense"].unique()]
    attacks = [a for a in ATTACK_ORDER if a in sub["attack"].unique()]
    out = {}
    for atk in attacks:
        means = {}
        for dfn in defenses:
            cell = _cells(sub, dfn, atk, mal_fraction, metric)
            if len(cell):
                means[dfn] = float(cell.mean())
        out[atk] = sorted(means.items(), key=lambda kv: kv[1], reverse=True)
    return out


def claims_report(df, mal_fraction) -> str:
    """Rank checks for every claim the text makes about the result tables."""
    lines = [
        "Claim check: where each defense actually ranks",
        "=" * 78,
        (f"malicious fraction = {mal_fraction:.0%}. Rank 1 = highest mean. "
        "Any sentence in the paper of the form 'SyPrFL achieves the "
        "best/second-best ...' must match a line below."),
        "",
    ]
    for dataset in sorted(df["dataset"].unique()):
        for metric, label in (("final_acc", "accuracy"), ("final_f1", "macro-F1")):
            lines.append(f"--- {dataset} / {label} ---")
            for atk, order in rankings(df, dataset, mal_fraction, metric).items():
                if not order:
                    continue
                pos = {d: i + 1 for i, (d, _) in enumerate(order)}
                top = ", ".join(f"{DEFENSE_NICE.get(d, d)} {v:.3f}"
                                for d, v in order[:3])
                sy = (f"SyPrFL rank {pos['syprfl']}/{len(order)}"
                      if "syprfl" in pos else "SyPrFL absent")
                lines.append(f"  {ATTACK_SHORT.get(atk, atk):6s} top3: {top}"
                             f"   | {sy}")
            lines.append("")

    # the "unique intersection" claim, checked against the capability table
    lines += ["--- capability intersection ---"]
    full = [d for d, c in DEFENSE_CAPABILITIES.items() if all(c.values())]
    prior = [d for d in full if d not in OURS]
    lines.append(f"  defenses with privacy + DP + Sybil-awareness: {full}")
    lines.append(f"  of which prior work: {prior if prior else 'none'}")
    lines.append("  -> the 'no prior protocol combines all three' claim holds "
                 "only against prior work; the projection-channel FoolsGold "
                 "variant introduced in this revision occupies the same cell "
                 "by design and is the ablation that tests whether DP-PCC is "
                 "needed there.")
    return "\n".join(lines)


def detection_table(df, mal_fraction) -> pd.DataFrame | None:
    """Flagging precision / recall / F1 per dataset and attack."""
    sub = df[(np.isclose(df["mal_fraction"], mal_fraction))
             & df["det_f1"].notna()]
    if len(sub) == 0:
        return None
    return (sub.groupby(["dataset", "defense", "attack"])
            [["det_precision", "det_recall", "det_f1", "n_flagged"]]
            .agg(["mean", "std"]).round(3))


def analysis_table(df) -> pd.DataFrame | None:
    """Measured rho_H, rho_S, sigma_H and the Eq. (20) ratio, per dataset."""
    cols = [c for c in ("rho_H", "rho_S", "sigma_H", "bias_ratio",
                        "mal_weight_mass") if c in df.columns]
    sub = df[df[cols].notna().any(axis=1)]
    if len(sub) == 0:
        return None
    return (sub.groupby(["dataset", "defense", "attack"])[cols]
            .agg(["mean", "std"]).round(4))


def to_latex(mat, dataset, mal_fraction, metric_label="Test accuracy"):
    cols = list(mat.columns)
    header = " & ".join(["Defense"] + cols[1:]) + " \\\\"
    lines = [
        "% Generated by scripts/make_tables.py",
        "\\begin{table}[t]", "\\centering",
        (f"\\caption{{{metric_label} on {dataset} under each attack "
        f"(malicious fraction {mal_fraction:.0%}, mean$\\pm$std over seeds). "
        "Higher is better.}}"),
        f"\\label{{tab:results-{dataset}-{int(mal_fraction*100)}}}",
        "\\footnotesize", "\\begin{tabular}{l" + "c" * (len(cols) - 1) + "}",
        "\\toprule", header, "\\midrule",
    ]
    for _, r in mat.iterrows():
        lines.append(" & ".join(str(r[c]) for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def capabilities_latex() -> str:
    def mark(v):
        return "\\checkmark" if v else "--"
    rows = []
    for name in DEFENSE_ORDER:
        cap = DEFENSE_CAPABILITIES.get(name)
        if cap is None:
            continue
        label = DEFENSE_NICE.get(name, name)
        if name in OURS:
            label = f"\\textbf{{{label}}}$^{{\\dagger}}$"
        rows.append(f"    {label} & {mark(cap['hides_updates'])} & "
                    f"{mark(cap['dp'])} & {mark(cap['sybil_aware'])} \\\\")
    return "\n".join([
        ("% Generated by scripts/make_tables.py from "
        "syprfl.defenses.registry.DEFENSE_CAPABILITIES"),
        "\\begin{table}[t]", "\\centering",
        ("\\caption{What each evaluated defense provides. "
        "\\emph{Hides updates}: the server never sees an individual client "
        "update. \\emph{DP}: a formal $(\\varepsilon,\\delta)$ guarantee with "
        "an accounted budget. \\emph{Sybil-aware}: uses cross-client "
        "relational structure. $^{\\dagger}$ introduced in this work.}"),
        "\\label{tab:capabilities}", "\\footnotesize",
        "\\begin{tabular}{@{}lccc@{}}", "\\toprule",
        "Defense & Hides updates & DP & Sybil-aware \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(Path.home() / "syprfl/results/experiments.csv"))
    ap.add_argument("--mal-fraction", type=float, default=0.3)
    ap.add_argument("--outdir", default=str(Path.home() / "syprfl/results/tables"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = int(args.mal_fraction * 100)

    for dataset in df["dataset"].unique():
        for metric, short, label in (("final_acc", "acc", "Test accuracy"),
                                     ("final_f1", "f1", "Macro-$F_1$")):
            mat = metric_matrix(df, dataset, args.mal_fraction, metric)
            logger.info("\n=== %s / %s (mal=%d%%) ===\n%s", dataset, metric,
                        tag, mat.to_string(index=False))
            (outdir / f"{short}_{dataset}_{tag}.txt").write_text(
                mat.to_string(index=False))
            (outdir / f"{short}_{dataset}_{tag}.tex").write_text(
                to_latex(mat, dataset, args.mal_fraction, label))

    asr = df[(df["attack"] == "A6_backdoor")
             & (np.isclose(df["mal_fraction"], args.mal_fraction))]
    if len(asr) and not (asr["final_asr"] < 0).all():
        piv = asr.pivot_table(index="defense", columns="dataset",
                              values="final_asr", aggfunc="mean")
        logger.info("\n=== A6 ASR (mal=%d%%) ===\n%s", tag, piv.to_string())
        piv.to_csv(outdir / f"asr_{tag}.csv")

    det = detection_table(df, args.mal_fraction)
    if det is not None:
        (outdir / f"detection_{tag}.txt").write_text(det.to_string())
        logger.info("\n=== detection quality ===\n%s", det.to_string())

    ana = analysis_table(df)
    if ana is not None:
        (outdir / "analysis_quantities.txt").write_text(ana.to_string())

    claims = claims_report(df, args.mal_fraction)
    (outdir / "claims.txt").write_text(claims + "\n")
    logger.info("\n%s", claims)

    (outdir / "capabilities.tex").write_text(capabilities_latex())
    logger.info("Tables written to %s", outdir)


if __name__ == "__main__":
    main()
