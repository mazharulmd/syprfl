"""Privacy accounting for the SyPrFL projection channel.

The projection channel is a Gaussian mechanism applied to
:math:`f(\\Delta_i)=\\boldsymbol{\\Pi}\\Delta_i \\in \\mathbb{R}^k`, released
once per round for :math:`T` rounds. This module turns the deployment
knobs :math:`(C, k, d, \\sigma, T)` into a reportable
:math:`(\\varepsilon,\\delta)` budget, and back.

Two things the paper needs and did not previously have in code:

1. **The sensitivity is stated, not assumed.** Eq. (4) calibrates the
   Gaussian mechanism against :math:`S_2(f)`, and Section 4.3 bounds
   :math:`S_2(f) \\le \\|\\boldsymbol{\\Pi}\\|_{\\mathrm{op}} C`. For
   :math:`\\boldsymbol{\\Pi}` with i.i.d. :math:`\\mathcal{N}(0,1/k)`
   entries, :math:`\\|\\boldsymbol{\\Pi}\\|_{\\mathrm{op}} \\approx
   1+\\sqrt{d/k}`, which at :math:`d\\approx 7\\times10^4, k=64` is
   :math:`\\approx 34` -- so the operator-norm route gives a *far* larger
   sensitivity than the norm of the update itself. The Johnson-
   Lindenstrauss route is much tighter: for an update fixed
   independently of :math:`\\boldsymbol{\\Pi}`,
   :math:`\\|\\boldsymbol{\\Pi}\\Delta\\| \\le (1+\\gamma)\\|\\Delta\\|` with
   probability :math:`1-\\beta` for :math:`\\gamma` shrinking as
   :math:`1/\\sqrt{k}`. Both are provided; the caller chooses and the
   choice is recorded with the number, because the resulting budgets
   differ by more than an order of magnitude.

2. **The budget is computed, not asserted.** :func:`epsilon_rdp` runs the
   standard Renyi-DP accountant for the Gaussian mechanism under
   :math:`T`-fold composition and converts to
   :math:`(\\varepsilon,\\delta)`; :func:`calibrate_sigma` inverts it, so
   an experiment can be configured by a target
   :math:`\\varepsilon` rather than by a bare noise scale.

References: Dwork & Roth (2014) Thm. A.1 for Eq. (4); Mironov (2017) for
Gaussian RDP; Canonne, Kamath & Steinke (2020) / Balle et al. (2020) for
the RDP-to-DP conversion used here; Johnson & Lindenstrauss (1984) and
Achlioptas (2003) for the projection-distortion bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Orders searched by the RDP-to-(eps, delta) conversion.
DEFAULT_ORDERS = (
    [1 + x / 10.0 for x in range(1, 100)]
    + list(range(11, 64))
    + [128, 256, 512, 1024]
)


# ----------------------------------------------------------------------
# sensitivity of the projection mechanism
# ----------------------------------------------------------------------
def operator_norm_bound(k: int, d: int, t: float = 2.0) -> float:
    """High-probability bound on ``||Pi||_op`` for Pi ~ N(0, 1/k)^{k x d}.

    Standard Gaussian-matrix concentration gives
    ``||Pi||_op <= (sqrt(d) + sqrt(k) + t) / sqrt(k)`` with probability at
    least ``1 - 2 exp(-t^2/2)``.
    """
    return (math.sqrt(d) + math.sqrt(k) + t) / math.sqrt(k)


def jl_distortion(k: int, beta: float = 1e-6) -> float:
    """Smallest ``gamma`` with ``P(||Pi v||^2 > (1+gamma) ||v||^2) <= beta``.

    For ``Pi`` with i.i.d. ``N(0, 1/k)`` entries and a vector ``v`` fixed
    independently of ``Pi``, ``||Pi v||^2 / ||v||^2`` is ``chi^2_k / k``,
    whose upper Chernoff tail is ``exp(-k(gamma - ln(1+gamma))/2)``. Only
    the upper tail matters for sensitivity, and this one-sided form stays
    meaningful at small ``k`` where the symmetric JL bound is vacuous.
    """
    target = 2.0 * math.log(1.0 / beta) / k
    lo, hi = 0.0, 1.0

    def excess(g):                       # gamma - ln(1+gamma), increasing on g>0
        return g - math.log1p(g)

    while excess(hi) < target:           # grow the bracket, never unbounded
        hi *= 2.0
        if hi > 1e12:
            return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if excess(mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def sensitivity(clip_C: float, k: int, d: int, mode: str = "jl",
                beta: float = 1e-6, neighbour: str = "add_remove",
                records_per_client: int | None = None) -> float:
    """L2 sensitivity of ``Delta -> Pi Delta`` under clipping at ``clip_C``.

    ``mode="operator"`` follows the worst-case bound quoted in the paper,
    ``mode="jl"`` the (much tighter) projection-isometry bound, and
    ``mode="isometry"`` the idealized ``S_2 = C`` used when the projection
    is treated as exactly norm-preserving.

    ``neighbour="add_remove"`` (a client's update present or absent, the
    convention of Eq. 4) gives ``S_2 <= bound``; ``neighbour="replace"``
    doubles it.

    ``records_per_client`` selects the *granularity* of the guarantee, and
    it changes the budget by orders of magnitude, so it has to be stated
    rather than left implicit:

    * ``None`` -- **client-level** DP: the protected unit is a client's
      entire participation, so the whole clipped update is sensitive and
      ``S_2`` is the bound above. This is the strongest reading of the
      paper's Section 4.3 and the most expensive: hiding a whole update
      requires noise on the order of the update itself.
    * an integer ``m`` -- **record-level** DP: the local update is treated
      as an average of ``m`` per-record contributions, so substituting one
      record moves it by at most ``2 C / m``. This is the DP-SGD-style
      reading and the only one under which a small ``sigma`` and a usable
      cohesion signal can coexist.
    """
    if mode == "operator":
        base = clip_C * operator_norm_bound(k, d)
    elif mode == "jl":
        base = clip_C * math.sqrt(1.0 + jl_distortion(k, beta))
    elif mode == "isometry":
        base = clip_C
    else:
        raise ValueError(f"unknown sensitivity mode {mode!r}")
    if records_per_client is not None:
        if records_per_client < 1:
            raise ValueError("records_per_client must be >= 1")
        return 2.0 * base / records_per_client
    return 2.0 * base if neighbour == "replace" else base


# ----------------------------------------------------------------------
# Gaussian mechanism: sigma <-> (eps, delta), one round
# ----------------------------------------------------------------------
def sigma_classic(epsilon: float, delta: float, sens: float) -> float:
    """Eq. (4) of the paper: ``sigma >= S_2 sqrt(2 ln(1.25/delta)) / eps``.

    Only valid for ``eps <= 1``; kept because it is the calibration the
    paper states. Prefer :func:`calibrate_sigma`, which is exact for all
    ``eps`` and accounts for composition.
    """
    return sens * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def epsilon_classic(sigma: float, delta: float, sens: float) -> float:
    """Inverse of :func:`sigma_classic` (per-round, no composition)."""
    return sens * math.sqrt(2.0 * math.log(1.25 / delta)) / sigma


# ----------------------------------------------------------------------
# RDP accounting over T rounds
# ----------------------------------------------------------------------
def rdp_gaussian(alpha: float, sigma: float, sens: float, rounds: int = 1) -> float:
    """RDP of ``rounds`` Gaussian releases at order ``alpha`` (Mironov 2017)."""
    return rounds * alpha * (sens ** 2) / (2.0 * sigma ** 2)


def _rdp_to_dp(alpha: float, rdp: float, delta: float) -> float:
    """Tight RDP -> (eps, delta) conversion (Canonne-Kamath-Steinke 2020)."""
    if alpha <= 1.0:
        return float("inf")
    return (rdp
            + math.log1p(-1.0 / alpha)
            - (math.log(delta) + math.log(alpha)) / (alpha - 1.0))


def epsilon_rdp(sigma: float, delta: float, sens: float, rounds: int,
                orders=DEFAULT_ORDERS) -> tuple[float, float]:
    """Cumulative ``(epsilon, best_order)`` after ``rounds`` Gaussian releases."""
    best_eps, best_alpha = float("inf"), float("nan")
    for alpha in orders:
        eps = _rdp_to_dp(alpha, rdp_gaussian(alpha, sigma, sens, rounds), delta)
        if eps < best_eps:
            best_eps, best_alpha = eps, alpha
    return best_eps, best_alpha


def calibrate_sigma(target_epsilon: float, delta: float, sens: float,
                    rounds: int, lo: float = 1e-6, hi: float = 1e9) -> float:
    """Smallest ``sigma`` whose ``rounds``-fold budget is <= ``target_epsilon``."""
    if epsilon_rdp(hi, delta, sens, rounds)[0] > target_epsilon:
        raise ValueError("target epsilon unreachable within the search range")
    for _ in range(200):
        mid = math.sqrt(lo * hi)                 # geometric bisection
        if epsilon_rdp(mid, delta, sens, rounds)[0] > target_epsilon:
            lo = mid
        else:
            hi = mid
    return hi


# ----------------------------------------------------------------------
# reportable budget
# ----------------------------------------------------------------------
@dataclass
class PrivacyBudget:
    """Everything needed to state the DP budget of one SyPrFL run."""
    sigma: float
    clip_C: float
    k: int
    d: int
    rounds: int
    delta: float
    sensitivity_mode: str
    sensitivity: float
    epsilon_round: float
    epsilon_total: float
    best_order: float
    records_per_client: int | None = None

    def as_row(self) -> dict:
        return {
            "dp_sigma": self.sigma,
            "dp_clip_C": self.clip_C,
            "dp_k": self.k,
            "dp_rounds": self.rounds,
            "dp_delta": self.delta,
            "dp_sens_mode": self.sensitivity_mode,
            "dp_unit": "client" if self.records_per_client is None else "record",
            "dp_sensitivity": round(self.sensitivity, 6),
            "dp_epsilon_round": round(self.epsilon_round, 6),
            "dp_epsilon_total": round(self.epsilon_total, 6),
        }

    def summary(self) -> str:
        return (f"sigma={self.sigma:g}, C={self.clip_C:g}, k={self.k}, "
                f"d={self.d}, T={self.rounds}, delta={self.delta:g}, "
                f"unit={'client' if self.records_per_client is None else 'record'}, "
                f"S2({self.sensitivity_mode})={self.sensitivity:.4g} -> "
                f"eps/round={self.epsilon_round:.4g}, "
                f"eps_total={self.epsilon_total:.4g} "
                f"(RDP order {self.best_order:g})")


def budget(sigma: float, clip_C: float, k: int, d: int, rounds: int,
           delta: float = 1e-5, sensitivity_mode: str = "jl",
           neighbour: str = "add_remove",
           records_per_client: int | None = None) -> PrivacyBudget:
    """Report the DP budget implied by a set of deployment parameters."""
    sens = sensitivity(clip_C, k, d, mode=sensitivity_mode, neighbour=neighbour,
                       records_per_client=records_per_client)
    eps_total, alpha = epsilon_rdp(sigma, delta, sens, rounds)
    eps_round, _ = epsilon_rdp(sigma, delta, sens, 1)
    return PrivacyBudget(
        sigma=sigma, clip_C=clip_C, k=k, d=d, rounds=rounds, delta=delta,
        sensitivity_mode=sensitivity_mode, sensitivity=sens,
        epsilon_round=eps_round, epsilon_total=eps_total, best_order=alpha,
        records_per_client=records_per_client,
    )




def noise_scale_from_multiplier(multiplier: float, clip_C: float, k: int, d: int,
                                sensitivity_mode: str = "jl",
                                neighbour: str = "add_remove",
                                records_per_client: int | None = None) -> float:
    """Absolute ``sigma`` for a DP-SGD-style noise *multiplier* ``z``.

    The DP literature parameterizes the Gaussian mechanism by
    ``z = sigma / S_2`` rather than by a bare ``sigma``, because only the
    ratio determines the budget: an absolute ``sigma`` means nothing
    without the clipping bound it sits next to. Runs that specify
    ``noise_multiplier`` instead of ``noise_sigma`` are therefore
    comparable across ``C`` and ``k``.
    """
    return multiplier * sensitivity(clip_C, k, d, mode=sensitivity_mode,
                                    neighbour=neighbour,
                                    records_per_client=records_per_client)



def sigma_for_budget(target_epsilon: float, clip_C: float, k: int, d: int,
                     rounds: int, delta: float = 1e-5,
                     sensitivity_mode: str = "jl",
                     neighbour: str = "add_remove",
                     records_per_client: int | None = None) -> float:
    """Noise scale achieving ``target_epsilon`` over ``rounds`` rounds."""
    sens = sensitivity(clip_C, k, d, mode=sensitivity_mode, neighbour=neighbour,
                       records_per_client=records_per_client)
    return calibrate_sigma(target_epsilon, delta, sens, rounds)
