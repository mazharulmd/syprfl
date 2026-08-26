"""Measure per-round overhead of each defense (paper Table 7).

Reviewer 3 asked for Table 7 to be given in detail and verified. The
numbers there were quoted rather than measured; this script produces them
from the implementations: server-side aggregation latency is timed on
realistic update tensors, and communication comes from the explicit model
in :mod:`syprfl.analysis.overhead`.

Two latency columns are reported, and the distinction matters for the
claim the table makes. The *aggregation-only* column isolates the server
step, where the defenses actually differ. The *end-to-end* column adds the
local training that every defense shares, which is what "per-round
latency" means for a deployment -- and which is the only reading under
which a mask-based scheme lands near ``1.0x``, since materializing
``O(n^2 d)`` mask bytes costs far more than a weighted mean does. Quoting
a single small number without saying which denominator it uses is what
made the original Table 7 hard to verify.

Secure aggregation is timed with its masks actually materialized
(``secagg_mode="float"``), not in the ``ideal`` shortcut the experiment
grid uses, so the reported cost is the real one.

Local training time is measured on one client and multiplied by the
client count, matching the sequential client simulation the experiments
use.

Usage::

    python scripts/measure_overhead.py --n-clients 50 --arch mlp --repeats 5
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from syprfl.analysis.overhead import relative_communication, uplink_bytes
from syprfl.defenses.fltrust import FLTrust
from syprfl.defenses.foolsgold import FoolsGold
from syprfl.defenses.foolsgold_dp import FoolsGoldDP
from syprfl.defenses.peiotds import PEIoTDS
from syprfl.defenses.registry import build_defense
from syprfl.defenses.syprfl_agg import SyPrFL
from syprfl.models import build_model
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

DEFENSES = ["fedavg", "secagg", "krum", "multikrum", "median", "trimmed_mean",
            "fltrust", "foolsgold", "dp_fedavg", "peiotds", "foolsgold_dp",
            "foolsgold_dp_proj", "syprfl"]
NICE = {"fedavg": "FedAvg", "secagg": "SecAgg", "krum": "Krum",
        "multikrum": "Multi-Krum", "median": "Median",
        "trimmed_mean": "Trimmed Mean", "fltrust": "FLTrust",
        "foolsgold": "FoolsGold", "dp_fedavg": "DP-FedAvg",
        "peiotds": "PEIoT-DS", "foolsgold_dp": "FoolsGold+DP",
        "foolsgold_dp_proj": "FoolsGold+DP (proj.)", "syprfl": "SyPrFL"}


def make_deltas(model, n_clients, n_malicious, seed=0):
    """Random client updates with a coordinated subgroup, as in a real round."""
    rng = np.random.default_rng(seed)
    ref = {k: v.detach().clone() for k, v in model.state_dict().items()}
    shared = {k: (torch.from_numpy(
        rng.normal(0, 0.01, size=tuple(v.shape)).astype("float32"))
        if v.dtype.is_floating_point else v.clone()) for k, v in ref.items()}
    deltas = []
    for i in range(n_clients):
        if i < n_malicious:
            deltas.append({k: v.clone() for k, v in shared.items()})
        else:
            deltas.append({k: (torch.from_numpy(
                rng.normal(0, 0.05, size=tuple(v.shape)).astype("float32"))
                if v.dtype.is_floating_point else v.clone())
                for k, v in ref.items()})
    return deltas


def build(defense, n_clients, n_malicious, model, root, k, rounds):
    if defense == "foolsgold":
        return FoolsGold(n_clients=n_clients).aggregate
    if defense in ("foolsgold_dp", "foolsgold_dp_proj"):
        d = FoolsGoldDP(n_clients=n_clients, k=k, total_rounds=rounds,
                        mode="projection" if defense.endswith("_proj") else "aggregate",
                        secagg_mode="float")
        return d.aggregate
    if defense == "syprfl":
        d = SyPrFL(k=k, n_clients=n_clients, total_rounds=rounds,
                   secagg_mode="float")
        return d.aggregate
    if defense == "peiotds":
        return PEIoTDS().aggregate
    if defense == "fltrust":
        ft = FLTrust(root[0], root[1], local_epochs=1)
        return lambda deltas, weights: ft.aggregate(deltas, weights,
                                                    global_model=model)
    if defense == "secagg":
        return build_defense("secagg", mode="float")
    return build_defense(defense, n_malicious=n_malicious)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-clients", type=int, default=50)
    ap.add_argument("--mal-fraction", type=float, default=0.3)
    ap.add_argument("--arch", default="mlp")
    ap.add_argument("--in-dim", type=int, default=115)
    ap.add_argument("--n-classes", type=int, default=11)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--samples-per-client", type=int, default=2000,
                    help="local shard size used to time local training")
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--outdir", default="results/overhead")
    args = ap.parse_args()

    model = build_model(args.arch, args.in_dim, args.n_classes)
    d = sum(v.numel() for v in model.state_dict().values()
            if v.dtype.is_floating_point)
    n_mal = int(round(args.mal_fraction * args.n_clients))
    deltas = make_deltas(model, args.n_clients, n_mal)
    weights = [100.0] * args.n_clients
    root = (np.random.default_rng(0).normal(
        0, 1, size=(200, args.in_dim)).astype("float32"),
        np.random.default_rng(1).integers(0, args.n_classes, size=200))

    logger.info("n=%d, d=%d, k=%d, arch=%s, %d repeats",
                args.n_clients, d, args.k, args.arch, args.repeats)
    train_s = _time_local_training(args) * args.n_clients
    logger.info("local training: %.1f ms per round for %d clients",
                train_s * 1e3, args.n_clients)

    results = {}
    for defense in DEFENSES:
        try:
            fn = build(defense, args.n_clients, n_mal, model, root, args.k,
                       args.rounds)
            fn(deltas, weights)                       # warm-up / state init
            times = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                fn(deltas, weights)
                times.append(time.perf_counter() - t0)
            results[defense] = {
                "latency_s": statistics.median(times),
                "latency_iqr": (max(times) - min(times)),
                "uplink_bytes": uplink_bytes(defense, args.n_clients, d, args.k),
                "comm_rel": relative_communication(defense, args.n_clients, d,
                                                   args.k),
            }
        except Exception as e:
            logger.error("%s failed: %s", defense, e)

    base = results["fedavg"]["latency_s"]
    base_e2e = train_s + base
    for r in results.values():
        r["e2e_s"] = train_s + r["latency_s"]
        r["e2e_rel"] = r["e2e_s"] / base_e2e
    lines = [
        (f"Per-round server-side overhead (n={args.n_clients}, d={d}, "
        f"k={args.k}, arch={args.arch}, median of {args.repeats} repeats)"),
        "=" * 78,
        (f"local training: {train_s*1e3:.1f} ms/round "
        f"({args.n_clients} clients x {args.samples_per_client} samples x "
        f"{args.local_epochs} epochs)"),
        "-" * 92,
        (f"{'Defense':22s} {'agg (ms)':>10s} {'agg rel.':>9s} "
        f"{'e2e rel.':>9s} {'uplink (KiB)':>13s} {'comm rel.':>10s}"),
        "-" * 92,
    ]
    for defense in DEFENSES:
        if defense not in results:
            continue
        r = results[defense]
        lines.append(f"{NICE[defense]:22s} {r['latency_s']*1e3:10.3f} "
                     f"{r['latency_s']/base:9.2f} {r['e2e_rel']:9.2f} "
                     f"{r['uplink_bytes']/1024:13.1f} {r['comm_rel']:10.3f}")
    lines += [
        "",
        ("'agg rel.' is the aggregation step alone, where the defenses "
        "differ; 'e2e rel.' adds the local training every defense shares "
        "and is the per-round figure a deployment sees. SecAgg, SyPrFL and "
        "FoolsGold+DP (proj.) are timed with the pairwise masks "
        "materialized, not through the 'ideal' shortcut the experiment "
        "grid uses, so these are the true costs. Quote whichever column "
        "the caption defines -- but quote which one."),
    ]
    text = "\n".join(lines)
    print(text)

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overhead.txt").write_text(text + "\n")
    (out / "overhead.tex").write_text(_latex(results, base, args, d))
    import csv as _csv
    with open(out / "overhead.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["defense", "latency_s", "latency_rel", "e2e_s",
                    "e2e_rel", "uplink_bytes", "comm_rel", "n_clients", "d",
                    "k", "arch", "train_s"])
        for defense, r in results.items():
            w.writerow([defense, r["latency_s"], r["latency_s"] / base,
                        r["e2e_s"], r["e2e_rel"], r["uplink_bytes"],
                        r["comm_rel"], args.n_clients, d, args.k, args.arch,
                        train_s])
    logger.info("Written to %s", out)


def _time_local_training(args):
    """Seconds of local training for one client, at the given shard size."""
    from syprfl.fl.client import Client
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(args.samples_per_client,
                               args.in_dim)).astype("float32")
    y = rng.integers(0, args.n_classes, size=args.samples_per_client)
    client = Client(0, X, y, batch_size=64, local_epochs=args.local_epochs,
                    lr=0.01)
    model = build_model(args.arch, args.in_dim, args.n_classes)
    client.local_train(model)                     # warm-up
    t0 = time.perf_counter()
    client.local_train(model)
    return time.perf_counter() - t0


def _latex(results, base, args, d):
    rows = []
    for defense in DEFENSES:
        if defense not in results:
            continue
        r = results[defense]
        name = NICE[defense]
        bold = defense == "syprfl"
        cells = [f"\\textbf{{{name}}}" if bold else name,
                 f"{r['e2e_rel']:.2f}", f"{r['latency_s']/base:.1f}",
                 f"{r['comm_rel']:.3f}"]
        if bold:
            cells[1:] = [f"\\textbf{{{c}}}" for c in cells[1:]]
        rows.append("    " + " & ".join(cells) + " \\\\")
    return "\n".join([
        "% Generated by scripts/measure_overhead.py",
        "\\begin{table}[t]",
        "\\centering",
        ("\\caption{Measured per-round overhead relative to FedAvg "
        f"($=1.00$) at $n={args.n_clients}$ clients, $d={d}$ parameters, "
        f"$k={args.k}$, median of {args.repeats} repeats. "
        "\\emph{Round} is the end-to-end round, local training included; "
        "\\emph{Agg.} isolates the server-side aggregation step, where the "
        "defenses actually differ and where mask materialization dominates. "
        "Communication is per-client uplink, including the SecAgg key "
        "exchange and secret shares. Lower is better.}"),
        "\\label{tab:overhead}",
        "\\footnotesize",
        "\\begin{tabular}{@{}lccc@{}}",
        "\\toprule",
        "\\textbf{Defense} & Round & Agg. & Communication \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])


if __name__ == "__main__":
    main()
