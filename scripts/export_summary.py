"""Export results CSVs into the flat schema used for the revision write-up.

Emits two files:
  <out>_runs.csv  - one row per run, columns:
      dataset, n, alpha, k, epsilon, seed, defense, attack,
      accuracy, macroF1, ASR, precision, recall, F1
  <out>_agg.csv   - mean +/- SD over seeds, one row per
      (dataset, n, alpha, k, epsilon, defense, attack)

Accepts several input CSVs so the old 3-seed grid, the regenerated SyPrFL
rows and any new blocks can be merged into one table. Later files win on
conflict, which is what you want when a block has been re-run: pass the
authoritative file last.

    python scripts/export_summary.py --csv results/full.csv \\
        results/syprfl_regen.csv --out results/tables/headline
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# results CSV column -> write-up column
RENAME = {
    "n_clients": "n",
    "final_acc": "accuracy",
    "final_f1": "macroF1",
    "final_asr": "ASR",
    "det_precision": "precision",
    "det_recall": "recall",
    "det_f1": "F1",
}
ID_COLS = ["dataset", "n", "alpha", "k", "epsilon", "defense", "attack"]
VAL_COLS = ["accuracy", "macroF1", "ASR", "precision", "recall", "F1"]
# what identifies a single run, for de-duplication across input files
DEDUP_COLS = ID_COLS + ["seed", "mal_fraction"]


def load(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        df["_source"] = Path(p).name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # columns that older CSVs predate
    for c in ("k", "epsilon", "noise_sigma", "det_precision", "det_recall",
              "det_f1", "det_precision_sd", "det_recall_sd", "det_f1_sd"):
        if c not in df.columns:
            df[c] = pd.NA

    df = df.rename(columns=RENAME)
    # columns synthesised above land as object/NAType, which groupby.agg
    # cannot reduce; force them to float so missing reads as NaN
    for c in VAL_COLS + ["k", "epsilon"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # ASR is -1 as a sentinel for "not a backdoor run"; NaN reads better
    df["ASR"] = df["ASR"].where(df["ASR"] >= 0)
    # later files win
    df = df.drop_duplicates(subset=DEDUP_COLS, keep="last")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True,
                    help="input results CSVs; later files win on conflict")
    ap.add_argument("--out", required=True, help="output path prefix")
    ap.add_argument("--mal-fraction", type=float, default=None,
                    help="keep only this mal_fraction (plus the clean runs)")
    ap.add_argument("--defenses", nargs="+", default=None)
    args = ap.parse_args()

    df = load(args.csv)

    if args.mal_fraction is not None:
        df = df[(df.mal_fraction == args.mal_fraction) | (df.attack == "none")]
    if args.defenses:
        df = df[df.defense.isin(args.defenses)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    runs = df[ID_COLS + ["seed", "mal_fraction"] + VAL_COLS].sort_values(
        ID_COLS + ["seed"])
    runs.to_csv(f"{out}_runs.csv", index=False)

    g = df.groupby(ID_COLS, dropna=False)[VAL_COLS]
    agg = g.agg(["mean", "std", "count"]).round(4)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(f"{out}_agg.csv", index=False)

    print(f"wrote {out}_runs.csv  ({len(runs)} runs)")
    print(f"wrote {out}_agg.csv   ({len(agg)} groups)")

    # readable mean+/-SD accuracy pivot for a quick eyeball
    if not agg.empty:
        piv = agg.pivot_table(index="defense", columns="attack",
                              values="accuracy_mean")
        print("\nmean accuracy by defense x attack:")
        print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
