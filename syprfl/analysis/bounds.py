"""Computable forms of the Section 7 bounds, and their empirical counterparts.

Reviewer 2 asked for two things that only exist on paper in the current
manuscript: an explicit definition and bound for
:math:`\\kappa(\\rho_S,\\rho_H)` in the robustness theorem (comment 12), and
empirical estimates of the honest heterogeneity floor :math:`\\rho_H`
(comment 10). This module provides both as functions, so the numbers in
the paper can be produced rather than asserted.

Detection bounds (Theorem 2)
----------------------------
:func:`fp_bound` and :func:`fn_bound` evaluate Eqs. (18) and (19) for a
given cluster size, threshold, and noise scale.

Robustness constant (Theorem 3)
-------------------------------
The theorem bounds

.. math::
    \\Bigl\\| \\Delta^{(t)}_{\\mathrm{global}} / \\textstyle\\sum_i w_i^{(t)}
      - \\bar\\Delta^{(t)}_{\\mathcal{H}} \\Bigr\\|
    \\;\\le\\; (\\kappa(\\rho_S,\\rho_H) + \\varepsilon_{\\mathrm{FN}})\\,
      \\sigma_{\\mathcal{H}}

but never says what :math:`\\kappa` *is*. :func:`kappa` uses the
decomposition in the theorem's own proof. Split the population into
detected Sybils :math:`\\mathcal{B}_D`, undetected Sybils
:math:`\\mathcal{B}_U`, and honest clients. After weighting:

* each flagged group of size :math:`|g|` carries total weight
  :math:`|g| \\cdot |g|^{-p} = |g|^{1-p}`, which is exactly :math:`1` at
  the published :math:`p=1` -- the "a whole Sybil group counts as one
  honest client" property;
* an undetected Sybil keeps weight :math:`1`, and there are
  :math:`f \\Pr[\\mathsf{FN}]` of them in expectation;
* every malicious update is confined to the aggregation-channel clipping
  ball, so its deviation from the honest mean is at most
  :math:`2C_{\\mathrm{agg}}`.

Writing :math:`W = (n-f) + \\sum_{g} |g|^{1-p}` for the total weight and
:math:`G` for the number of flagged groups, the malicious weight mass is
:math:`G/W` and

.. math::
    \\kappa \\;=\\; \\frac{G}{W}\\cdot\\frac{2 C_{\\mathrm{agg}}}{\\sigma_H},
    \\qquad
    \\varepsilon_{\\mathrm{FN}} \\;=\\;
      \\frac{f\\Pr[\\mathsf{FN}]}{W}\\cdot\\frac{2C_{\\mathrm{agg}}}{\\sigma_H}.

The dependence on :math:`\\rho_S/\\rho_H` enters through
:math:`\\Pr[\\mathsf{FN}]`, which is what the separation actually controls:
:math:`\\kappa` is *decreasing* in the separation and bounded by
:math:`\\mathcal{O}(G/n)` -- it does **not** vanish as
:math:`\\rho_S/\\rho_H \\to 0`, because a perfectly detected group still
retains the influence of one honest client by construction. The theorem's
"``kappa -> 0``" phrasing therefore overstates it; :func:`kappa_floor`
returns the residual value that survives perfect detection, and
:func:`empirical_bias_ratio` measures the left-hand side directly so the
inequality can be checked round by round instead of taken on faith.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from syprfl.defenses._flatten import stack_deltas


# ----------------------------------------------------------------------
# Theorem 2: detection error bounds
# ----------------------------------------------------------------------
def fp_bound(group_size: int, mu_H: float, threshold: float,
             sigma: float) -> float:
    """Eq. (18): ``Pr[FP] <= 2 exp(-|g| (mu_H - tau/gamma)^2 / (2 sigma^2))``."""
    u = mu_H - threshold
    if u <= 0:
        return 1.0
    return min(1.0, 2.0 * math.exp(-group_size * u * u / (2.0 * sigma ** 2)))


def fn_bound(group_size: int, mu_S: float, threshold: float,
             sigma: float) -> float:
    """Eq. (19): ``Pr[FN] <= 2 exp(-|g| (tau/gamma - mu_S)^2 / (2 sigma^2))``."""
    u = threshold - mu_S
    if u <= 0:
        return 1.0
    return min(1.0, 2.0 * math.exp(-group_size * u * u / (2.0 * sigma ** 2)))


def sybil_cohesion_ceiling(rho_S: float, sigma: float, k: int) -> float:
    """``mu_S <= rho_S + sigma sqrt(2k)``: the Gaussian noise floor of Thm 2."""
    return rho_S + sigma * math.sqrt(2.0 * k)


# ----------------------------------------------------------------------
# Theorem 3: the robustness constant
# ----------------------------------------------------------------------
def total_weight(n: int, f: int, group_sizes, trust_power: float = 1.0) -> float:
    """``W = (n - f) + sum_g |g|^{1-p}`` for flagged groups ``group_sizes``."""
    return (n - f) + sum(g ** (1.0 - trust_power) for g in group_sizes)


def kappa(n: int, f: int, group_sizes, agg_clip_C: float, sigma_H: float,
          trust_power: float = 1.0) -> float:
    """The detected-Sybil term of Eq. (20); see the module docstring."""
    if sigma_H <= 0:
        return float("inf")
    W = total_weight(n, f, group_sizes, trust_power)
    mass = sum(g ** (1.0 - trust_power) for g in group_sizes) / W
    return mass * (2.0 * agg_clip_C / sigma_H)


def kappa_floor(n: int, f: int, n_groups: int, agg_clip_C: float,
                sigma_H: float, trust_power: float = 1.0) -> float:
    """Value of :func:`kappa` under perfect detection of ``n_groups`` groups."""
    sizes = [max(1, f // max(1, n_groups))] * n_groups
    return kappa(n, f, sizes, agg_clip_C, sigma_H, trust_power)


def epsilon_fn(n: int, f: int, group_sizes, pr_fn: float, agg_clip_C: float,
               sigma_H: float, trust_power: float = 1.0) -> float:
    """The undetected-Sybil term of Eq. (20)."""
    if sigma_H <= 0:
        return float("inf")
    W = total_weight(n, f, group_sizes, trust_power)
    return (f * pr_fn / W) * (2.0 * agg_clip_C / sigma_H)


# ----------------------------------------------------------------------
# empirical counterparts
# ----------------------------------------------------------------------
def honest_dispersion(deltas, honest_ids) -> float:
    """``sigma_H``: RMS distance of honest updates from their own mean."""
    if len(honest_ids) < 2:
        return 0.0
    M = stack_deltas([deltas[i] for i in honest_ids])
    centre = M.mean(dim=0)
    return float(torch.sqrt(((M - centre) ** 2).sum(dim=1).mean()))


def empirical_bias_ratio(deltas, weights, honest_ids, aggregate=None) -> float:
    """LHS of Eq. (20) in units of ``sigma_H``.

    ``||sum_i w_i D_i / sum_i w_i - mean_{honest} D_i|| / sigma_H``. Pass
    ``aggregate`` (a flat vector) to score the aggregate the defense
    actually produced; otherwise the weighted mean of ``deltas`` is used.
    """
    honest_ids = list(honest_ids)
    if len(honest_ids) < 2:
        return float("nan")
    M = stack_deltas(deltas)
    w = torch.tensor([float(x) for x in weights], dtype=M.dtype)
    if float(w.sum()) <= 0:
        return float("nan")
    agg = (aggregate if aggregate is not None
           else (M * w.view(-1, 1)).sum(dim=0) / w.sum())
    honest_mean = M[honest_ids].mean(dim=0)
    sigma_H = honest_dispersion(deltas, honest_ids)
    if sigma_H <= 0:
        return float("nan")
    return float((agg - honest_mean).norm() / sigma_H)


def cohesion_stats(projections, ids) -> dict:
    """Pairwise-distance statistics of a subset of projections.

    Used to estimate ``rho_H`` (over honest clients) and ``rho_S`` (over
    the members of one Sybil group) from a real run.
    """
    P = np.asarray(projections)[list(ids)]
    if len(P) < 2:
        return {"n": len(P), "mean": float("nan"), "median": float("nan"),
                "min": float("nan"), "p10": float("nan")}
    diff = P[:, None, :] - P[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    iu = np.triu_indices(len(P), k=1)
    vals = dist[iu]
    return {"n": len(P), "mean": float(vals.mean()),
            "median": float(np.median(vals)), "min": float(vals.min()),
            "p10": float(np.percentile(vals, 10))}


def detection_metrics(flagged, malicious_ids, n_clients) -> dict:
    """Precision / recall / F1 of the flagging operation (Section 9.4)."""
    flagged = set(int(i) for i in flagged)
    mal = set(int(i) for i in malicious_ids)
    tp = len(flagged & mal)
    fp = len(flagged - mal)
    fn = len(mal - flagged)
    tn = n_clients - tp - fp - fn
    prec = tp / (tp + fp) if (tp + fp) else (1.0 if not mal else 0.0)
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"det_tp": tp, "det_fp": fp, "det_fn": fn, "det_tn": tn,
            "det_precision": prec, "det_recall": rec, "det_f1": f1}
