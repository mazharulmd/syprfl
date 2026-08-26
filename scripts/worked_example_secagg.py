"""Worked numerical example for the weighted SecAgg construction (Sec. 6.3).

Reviewer 2, comment 16 asks for a concrete numerical instance of
Eqs. (12)-(13). This script produces one: a four-client round in which
clients 1 and 2 form a flagged Sybil group (trust weight 1/|g| = 1/2)
while clients 0 and 3 are honest (weight 1), over a three-dimensional
toy update. It prints

  * the plaintext updates (which the server never sees),
  * each client's total mask and its masked submission,
  * the naive weighted sum of masked submissions, which is corrupted,
  * ``Unmask({w_i}) = sum_{i<j} (w_i - w_j) s_{i,j}``,
  * the recovered ``sum_i w_i Delta_i`` and its error,

in the finite field the protocol actually runs in, and repeats the check
over floats. A LaTeX table for the paper is written next to the text
output.

Usage::

    python scripts/worked_example_secagg.py [--outdir results/worked_example]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from syprfl.defenses.secagg import (
    FIELD_MODULUS,
    FIXED_POINT_BITS,
    client_mask,
    decode_field,
    encode_field,
    mask_updates,
    pairwise_seeds,
    unmask,
    weighted_secagg,
)

# A flagged group {1,2} of size 2 gets w = 1/|g| = 0.5 by Eq. (11).
DELTAS = np.array([
    [0.250, -0.125, 0.500],     # C0  honest
    [-0.750, 0.375, 0.125],     # C1  Sybil (flagged)
    [-0.750, 0.375, 0.125],     # C2  Sybil (flagged), same target update
    [0.500, 0.250, -0.375],     # C3  honest
], dtype=np.float64)
WEIGHTS = [1.0, 0.5, 0.5, 1.0]
SEED = 20260826


def _fmt(v, prec=6):
    return "[" + ", ".join(f"{x:+.{prec}f}" for x in np.asarray(v, dtype=float)) + "]"


def _fmt_int(v):
    return "[" + ", ".join(f"{int(x)}" for x in np.asarray(v)) + "]"


def run(outdir: Path) -> str:
    n, d = DELTAS.shape
    seeds = pairwise_seeds(n, SEED)
    target = (np.asarray(WEIGHTS)[:, None] * DELTAS).sum(axis=0)

    L: list[str] = []
    add = L.append
    add("Worked example: weighted secure aggregation (paper Sec. 6.3)")
    add("=" * 72)
    add(f"n = {n} clients, d = {d}, field F_q with q = {FIELD_MODULUS}, "
        f"fixed-point scale 2^{FIXED_POINT_BITS}")
    add("Trust weights from Eq. (11): clients {1,2} form a flagged Sybil "
        "group of size 2 (w = 1/2); clients {0,3} are honest (w = 1).")
    add("")
    add("Plaintext updates Delta_i (never seen by the server):")
    for i in range(n):
        add(f"  C{i}  w={WEIGHTS[i]:<4} Delta_{i} = {_fmt(DELTAS[i], 3)}")
    add("")
    add(f"Ground truth  sum_i w_i Delta_i = {_fmt(target)}")
    add("")

    # ---- field backend (what the protocol actually computes) ----------
    add("-" * 72)
    add("A. Finite-field backend (faithful protocol arithmetic)")
    add("-" * 72)
    add("Pairwise seeds s_{i,j} (from the DH shared secret in the real protocol):")
    for (i, j), s in seeds.items():
        stream = np.random.default_rng(s).integers(0, FIELD_MODULUS, size=d,
                                                   dtype=np.uint64)
        add(f"  s_{{{i},{j}}} = {s}   ->  PRG stream {_fmt_int(stream)}")
    add("")

    masked = mask_updates([DELTAS[i] for i in range(n)], seeds, mode="field")
    add("Masked submissions  hat_Delta_i = Delta_i + sum_j m_{i,j}  (mod q):")
    for i in range(n):
        m_i = client_mask(i, n, seeds, d, mode="field")
        add(f"  C{i}: mask {_fmt_int(m_i)}")
        add(f"      hat_Delta_{i} = {_fmt_int(masked[i])}")
    add("")
    add("Each submission is uniform over F_q^d, so it reveals nothing about "
        "Delta_i on its own.")
    add("")

    # naive (wrong) server-side weighting
    w_enc = encode_field(np.asarray(WEIGHTS))
    S = np.zeros(d, dtype=np.uint64)
    for i in range(n):
        S = np.mod(S + np.mod(np.repeat(w_enc[i:i + 1], d).astype(np.uint64)
                              * masked[i].astype(np.uint64), FIELD_MODULUS),
                   FIELD_MODULUS)
    naive = decode_field(S, 2 * FIXED_POINT_BITS)
    add(f"Naive weighted sum  S = sum_i w_i hat_Delta_i  = {_fmt(naive)}")
    add(f"  -> error vs ground truth: {_fmt(naive - target)}   "
        "(masks no longer cancel: this is the failure mode described in the text)")
    add("")

    R = unmask(WEIGHTS, seeds, d, mode="field")
    add(f"Unmask({{w_i}}) = sum_{{i<j}} (w_i - w_j) s_{{i,j}} = {_fmt_int(R)}  (field elements)")
    add("  Only the pairs with w_i != w_j contribute: (0,1), (0,2), (1,3), (2,3);")
    add("  the pairs (0,3) and (1,2) have equal weights and cancel exactly.")
    add("")

    rec = weighted_secagg(masked, WEIGHTS, seeds, mode="field")
    err = np.abs(rec - target).max()
    add(f"Recovered  S - Unmask({{w_i}})           = {_fmt(rec)}")
    add(f"Ground truth sum_i w_i Delta_i         = {_fmt(target)}")
    add(f"Max abs error = {err:.3e}  "
        f"(= fixed-point quantization only, bounded by 2^-{FIXED_POINT_BITS} "
        "per coordinate)")
    add("")
    add("The server holds the trust-weighted sum and nothing else: no "
        "individual Delta_i is recoverable from the transcript.")
    add("")

    # ---- float backend ------------------------------------------------
    add("-" * 72)
    add("B. Float backend (same algebra, no quantization)")
    add("-" * 72)
    masked_f = mask_updates([DELTAS[i] for i in range(n)], seeds, mode="float")
    rec_f = weighted_secagg(masked_f, WEIGHTS, seeds, mode="float").numpy()
    add(f"Recovered = {_fmt(rec_f, 9)}")
    add(f"Max abs error = {np.abs(rec_f - target).max():.3e}")
    add("")

    # ---- unweighted sanity check --------------------------------------
    add("-" * 72)
    add("C. Degenerate case: all weights equal -> Unmask = 0")
    add("-" * 72)
    eq = [1.0] * n
    R0 = unmask(eq, seeds, d, mode="float").numpy()
    add(f"Unmask({{1,...,1}}) = {_fmt(R0, 9)}  (standard SecAgg: masks cancel "
        "on their own)")

    text = "\n".join(L)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "weighted_secagg_example.txt").write_text(text + "\n")
    (outdir / "weighted_secagg_example.tex").write_text(_latex(masked, rec, target))
    return text


def _latex(masked, rec, target) -> str:
    n, d = DELTAS.shape
    rows = []
    for i in range(n):
        rows.append(
            f"    $C_{i}$ & ${WEIGHTS[i]}$ & ${_fmt(DELTAS[i], 3)}$ & "
            f"${_fmt_int(masked[i])}$ \\\\"
        )
    return "\n".join([
        "% Generated by scripts/worked_example_secagg.py",
        "\\begin{table}[t]",
        "\\centering",
        ("\\caption{Worked instance of the weighted secure-aggregation "
        "construction (Eqs.~\\eqref{eq:weighted-sum}--\\eqref{eq:weighted-unmask}) "
        f"with $n={n}$, $d={d}$, and a flagged Sybil group $\\{{C_1,C_2\\}}$. "
        "The masked submissions are uniform over $\\mathbb{F}_q$; subtracting "
        "$\\mathsf{Unmask}(\\{w_i\\})$ recovers the trust-weighted sum exactly, "
        "up to fixed-point quantization.}"),
        "\\label{tab:secagg-example}",
        "\\footnotesize",
        "\\begin{tabular}{@{}llll@{}}",
        "\\toprule",
        "Client & $w_i$ & $\\Delta_i$ & $\\widehat{\\Delta}_i \\bmod q$ \\\\",
        "\\midrule",
        *rows,
        "\\midrule",
        (f"\\multicolumn{{4}}{{@{{}}l@{{}}}}{{Recovered $\\sum_i w_i\\Delta_i$: "
        f"${_fmt(rec)}$}} \\\\"),
        f"\\multicolumn{{4}}{{@{{}}l@{{}}}}{{Ground truth: ${_fmt(target)}$}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results/worked_example")
    args = ap.parse_args()
    print(run(Path(args.outdir)))


if __name__ == "__main__":
    main()
