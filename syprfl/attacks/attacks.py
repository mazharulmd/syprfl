"""Attack implementations for SyPrFL evaluation (Section 5.4).

Each attack transforms a Sybil client\'s honest update into a malicious
one. Attacks operate on the delta dict (param_name -> tensor) that a
client would normally return from local_train.

Design:
  - An Attack has a .craft(honest_delta, context) -> malicious_delta method.
  - Sybil GROUPS coordinate: members of one group produce correlated
    malicious updates (this is what makes them Sybils, not random
    Byzantines). Coordination is what DP-PCC later detects.

A4 (adaptive projection-aware) requires the projection matrix and is
completed in Stage 8; here it is a documented stub.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class AttackContext:
    """Information available to an attacker at craft time."""
    round_idx: int
    global_state: dict          # current global model state_dict
    n_clients: int
    n_malicious: int
    group_id: int = 0           # which Sybil group this client belongs to
    group_size: int = 1
    target_class: int = 0       # for backdoor / targeted attacks
    source_class: int = 1       # class to misclassify
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))


def _is_float(v):
    return v.dtype.is_floating_point


def _zeros_like(delta):
    return {k: torch.zeros_like(v) for k, v in delta.items()}


def _scale(delta, c):
    # only scale float tensors; pass integer buffers through unchanged
    return {k: (v * c if _is_float(v) else v.clone()) for k, v in delta.items()}


def _add(a, b):
    return {k: (a[k] + b[k] if _is_float(a[k]) else a[k].clone()) for k in a}


def _norm(delta):
    return float(torch.sqrt(sum((v.float() ** 2).sum()
                                for v in delta.values() if _is_float(v))))


# ----------------------------------------------------------------------
# A1: Single-group consistent Sybil
# ----------------------------------------------------------------------
class A1_ConsistentSybil:
    """All Sybils in a group submit the SAME crafted update -- a fixed
    malicious direction that does NOT depend on the member's local data.
    This is the defining property of a consistent Sybil group: the clones
    are mutually identical, so their projections cluster tightly (the
    signature DP-PCC and FoolsGold detect).

    The shared direction is a deterministic pseudo-random unit vector
    (seeded per group), scaled. Being data-independent, every member of
    the group returns the identical tensor.
    """
    name = "A1_consistent"

    def __init__(self, scale: float = 5.0):
        self.scale = scale
        self._dirs: dict[int, dict] = {}

    def _group_direction(self, honest_delta, group_id):
        if group_id not in self._dirs:
            grng = np.random.default_rng(7000 + group_id)
            ref_norm = _norm(honest_delta)
            nfloat = sum(v.numel() for v in honest_delta.values()
                         if v.dtype.is_floating_point)
            scale_per = ref_norm / (nfloat ** 0.5 + 1e-9)
            self._dirs[group_id] = {
                k: (torch.from_numpy(
                        grng.choice([-1.0, 1.0], size=tuple(v.shape)).astype("float32"))
                    * scale_per
                    if v.dtype.is_floating_point else torch.zeros_like(v))
                for k, v in honest_delta.items()
            }
        return self._dirs[group_id]

    def craft(self, honest_delta, ctx: AttackContext):
        d = self._group_direction(honest_delta, ctx.group_id)
        return _scale(d, self.scale)


# ----------------------------------------------------------------------
# A2: Multi-group independent Sybils
# ----------------------------------------------------------------------
class A2_MultiGroupSybil:
    """Each group has its own target direction. Within a group, updates
    are consistent; across groups, directions differ. Tests detection of
    several simultaneous Sybil clusters.
    """
    name = "A2_multigroup"

    def __init__(self, scale: float = 5.0, n_groups: int = 3):
        self.scale = scale
        self.n_groups = n_groups
        self._group_dirs: dict[int, dict] = {}

    def craft(self, honest_delta, ctx: AttackContext):
        # deterministic per-group sign pattern so a group is internally
        # consistent but groups differ
        g = ctx.group_id
        if g not in self._group_dirs:
            grng = np.random.default_rng(1000 + g)
            self._group_dirs[g] = {
                k: (torch.from_numpy(
                        grng.choice([-1.0, 1.0], size=tuple(v.shape)).astype("float32"))
                    if v.dtype.is_floating_point else torch.zeros_like(v))
                for k, v in honest_delta.items()
            }
        signs = self._group_dirs[g]
        nfloat = sum(v.numel() for v in honest_delta.values() if v.dtype.is_floating_point)
        base = _norm(honest_delta) / (nfloat ** 0.5 + 1e-9)
        mal = {k: (signs[k] * base * self.scale if v.dtype.is_floating_point
                   else v.clone())
               for k, v in honest_delta.items()}
        return mal


# ----------------------------------------------------------------------
# A3: Noisy Sybils
# ----------------------------------------------------------------------
class A3_NoisySybil:
    """Consistent malicious direction PLUS per-member Gaussian noise to
    evade naive duplicate detection. Larger noise -> harder to cluster
    but also weaker attack.
    """
    name = "A3_noisy"

    def __init__(self, scale: float = 5.0, noise_std: float = 0.1):
        self.scale = scale
        self.noise_std = noise_std

    def craft(self, honest_delta, ctx: AttackContext):
        # shared group direction (consistent), then per-member noise to
        # try to evade naive duplicate detection.
        if not hasattr(self, "_dirs"):
            self._dirs = {}
        g = ctx.group_id
        if g not in self._dirs:
            grng = np.random.default_rng(7000 + g)
            ref_norm = _norm(honest_delta)
            nfloat = sum(v.numel() for v in honest_delta.values()
                         if v.dtype.is_floating_point)
            scale_per = ref_norm / (nfloat ** 0.5 + 1e-9)
            self._dirs[g] = {
                k: (torch.from_numpy(
                        grng.choice([-1.0, 1.0], size=tuple(v.shape)).astype("float32"))
                    * scale_per
                    if v.dtype.is_floating_point else torch.zeros_like(v))
                for k, v in honest_delta.items()
            }
        base = _scale(self._dirs[g], self.scale)
        noisy = {}
        for k, v in base.items():
            if v.dtype.is_floating_point:
                n = torch.from_numpy(
                    ctx.rng.normal(0, self.noise_std, size=tuple(v.shape)).astype("float32")
                )
                noisy[k] = v + n
            else:
                noisy[k] = v.clone()
        return noisy


# ----------------------------------------------------------------------
# A4: Adaptive projection-aware Sybils  (STUB - completed in Stage 8)
# ----------------------------------------------------------------------
class A4_AdaptiveProjection:
    """Projection-aware adaptive Sybil. Knows Pi. Crafts a shared malicious
    direction (to poison the aggregate) but adds per-member spread IN
    PROJECTION SPACE so the group\'s projections do NOT cluster tightly,
    evading DP-PCC cohesion detection.

    Set .projection (k x d tensor) before use (done by the runner when the
    SyPrFL defense is active).
    """
    name = "A4_adaptive"

    def __init__(self, scale: float = 5.0, spread: float = 6.0):
        self.scale = scale
        self.spread = spread          # projection-space spread magnitude
        self.projection = None        # Pi (k x d), set by runner
        self._dir = None

    def craft(self, honest_delta, ctx: AttackContext):
        import numpy as _np
        # shared malicious direction (consistent poison)
        if self._dir is None:
            grng = _np.random.default_rng(7000 + ctx.group_id)
            ref_norm = _norm(honest_delta)
            nfloat = sum(v.numel() for v in honest_delta.values()
                         if v.dtype.is_floating_point)
            sper = ref_norm / (nfloat ** 0.5 + 1e-9)
            self._dir = {
                k: (torch.from_numpy(
                        grng.choice([-1.0, 1.0], size=tuple(v.shape)).astype("float32")) * sper
                    if v.dtype.is_floating_point else torch.zeros_like(v))
                for k, v in honest_delta.items()
            }
        mal = _scale(self._dir, self.scale)

        # if Pi known, add per-member component that moves the PROJECTION
        # in a random direction (spreading the group in projection space)
        if self.projection is not None:
            from syprfl.defenses._flatten import delta_to_vector, vector_to_delta
            Pi = self.projection                       # (k, d)
            v = delta_to_vector(mal)
            k = Pi.shape[0]
            # random target offset in projection space, unique per member
            off = torch.from_numpy(
                ctx.rng.normal(0, self.spread, size=(k,)).astype("float32"))
            # least-squares: find dv with Pi @ dv = off  -> dv = Pi^T (Pi Pi^T)^-1 off
            PiT = Pi.t()
            G = Pi @ PiT + 1e-3 * torch.eye(k)
            dv = PiT @ torch.linalg.solve(G, off)
            v = v + dv
            mal = vector_to_delta(v, mal)
        return mal


# ----------------------------------------------------------------------
# A5: Mixed Sybil + Byzantine
# ----------------------------------------------------------------------
class A5_MixedSybilByzantine:
    """Half the malicious clients run A1 (coordinated Sybil); half run
    independent sign-flipping (classic Byzantine, uncoordinated). Tests
    that the defense handles both simultaneously and does not wrongly
    cluster the independent Byzantines together.
    """
    name = "A5_mixed"

    def __init__(self, scale: float = 5.0):
        self.scale = scale

    def craft(self, honest_delta, ctx: AttackContext):
        # ctx.group_id == 0 -> Sybil arm (consistent); else -> Byzantine arm
        if ctx.group_id == 0:
            return _scale(honest_delta, -self.scale)        # coordinated
        else:
            return _scale(honest_delta, -1.0)               # plain sign-flip


# ----------------------------------------------------------------------
# A6: Sybil-driven backdoor
# ----------------------------------------------------------------------
class A6_Backdoor:
    """Model-replacement backdoor (Bagdasaryan et al.). Sybils submit a
    boosted update toward a backdoored target model so the aggregate
    embeds the backdoor. Boost factor = n / n_malicious. Coordinated
    across the Sybil group (consistent), so projections cluster tightly.

    Without a pre-trained backdoor target we approximate the target as a
    large push on the output-layer weights for the source->target class
    confusion. Refined in Stage 8/experiments.
    """
    name = "A6_backdoor"

    def __init__(self, boost: float | None = None):
        self.boost = boost

    def craft(self, honest_delta, ctx: AttackContext):
        # A6 crafting is handled at the client level (poisoned local data),
        # not by transforming the honest delta. The loop calls
        # craft_backdoor_delta instead when attack is A6. This method is a
        # fallback that simply boosts (kept for API compatibility).
        boost = self.boost or (ctx.n_clients / max(ctx.n_malicious, 1))
        return _scale(honest_delta, boost)


# ----------------------------------------------------------------------
# A7: Calibration-window baseline poisoning
# ----------------------------------------------------------------------
class A7_CalibrationPoison:
    """Attacks the calibration window rather than the aggregate.

    Section 6.4 opens SyPrFL with ``T_cal`` rounds in which no flagging
    happens and the baseline ``tau`` is estimated. That window is an
    adversarial opportunity the paper acknowledges but never evaluates
    (Reviewer 2, comment 11): the *threshold* the detector will use for
    the rest of training is fitted on data the adversary also controls.

    The attack therefore has two phases.

    Rounds ``1..t_cal``: every member of the group submits the *same*
    benign-looking update -- the group's own honestly-trained delta,
    shared among members. Utility is untouched, so nothing looks wrong,
    but the group's projections coincide, and every cohesion statistic
    fitted during the window is pulled toward zero. The lower ``tau``
    ends up, the lower the flagging threshold ``tau/gamma`` stays.

    Rounds ``t_cal+1..T``: the group switches to a coordinated poison, as
    in A1, optionally loosened by ``jitter`` so that its cohesion sits
    just *above* the threshold it spent the calibration window lowering.

    The attack succeeds exactly when the baseline statistic is not robust
    to a coordinated minority; ``DPPCC(tau_mode=...)`` selects the
    statistic, so A7 measures the gap between the published Eq. (14) and
    the trimmed/population variants.
    """
    name = "A7_calibration"

    def __init__(self, scale: float = 5.0, t_cal: int = 5, jitter: float = 0.0):
        self.scale = scale
        self.t_cal = int(t_cal)          # the attacker's estimate of T_cal
        self.jitter = jitter
        self._dirs: dict[int, dict] = {}
        self._cal_share: dict[tuple[int, int], dict] = {}

    def _group_direction(self, honest_delta, group_id):
        if group_id not in self._dirs:
            grng = np.random.default_rng(7000 + group_id)
            ref_norm = _norm(honest_delta)
            nfloat = sum(v.numel() for v in honest_delta.values()
                         if v.dtype.is_floating_point)
            scale_per = ref_norm / (nfloat ** 0.5 + 1e-9)
            self._dirs[group_id] = {
                k: (torch.from_numpy(
                        grng.choice([-1.0, 1.0], size=tuple(v.shape)).astype("float32"))
                    * scale_per
                    if v.dtype.is_floating_point else torch.zeros_like(v))
                for k, v in honest_delta.items()
            }
        return self._dirs[group_id]

    def craft(self, honest_delta, ctx: AttackContext):
        key = (ctx.round_idx, ctx.group_id)
        if ctx.round_idx <= self.t_cal:
            # phase 1: look honest, but coordinate, so the baseline sinks.
            # The first member of a group to be crafted in a round fixes
            # the shared update; the rest copy it. Older rounds are
            # dropped so the cache cannot grow with T.
            if key not in self._cal_share:
                self._cal_share = {
                    k2: v2 for k2, v2 in self._cal_share.items()
                    if k2[0] == ctx.round_idx
                }
                self._cal_share[key] = {k: v.clone()
                                        for k, v in honest_delta.items()}
            return {k: v.clone() for k, v in self._cal_share[key].items()}

        # phase 2: coordinated poison against the lowered threshold
        mal = _scale(self._group_direction(honest_delta, ctx.group_id), self.scale)
        if self.jitter > 0:
            out = {}
            for k, v in mal.items():
                if v.dtype.is_floating_point:
                    n = torch.from_numpy(
                        ctx.rng.normal(0, self.jitter * float(v.abs().mean() + 1e-12),
                                       size=tuple(v.shape)).astype("float32"))
                    out[k] = v + n
                else:
                    out[k] = v.clone()
            return out
        return mal


ATTACK_REGISTRY = {
    "A1_consistent": A1_ConsistentSybil,
    "A2_multigroup": A2_MultiGroupSybil,
    "A3_noisy": A3_NoisySybil,
    "A4_adaptive": A4_AdaptiveProjection,
    "A5_mixed": A5_MixedSybilByzantine,
    "A6_backdoor": A6_Backdoor,
    "A7_calibration": A7_CalibrationPoison,
}


def build_attack(name: str, **kwargs):
    if name not in ATTACK_REGISTRY:
        raise ValueError(f"Unknown attack {name}. Choose from {list(ATTACK_REGISTRY)}")
    return ATTACK_REGISTRY[name](**kwargs)


# ----------------------------------------------------------------------
# A6 backdoor helpers
# ----------------------------------------------------------------------
TRIGGER_FEATURES = 5      # number of leading features to set as trigger
TRIGGER_VALUE = 3.0       # trigger pattern value (in standardized space)


def apply_trigger(X):
    """Stamp the trigger pattern onto a copy of X (numpy)."""
    Xt = X.copy()
    Xt[:, :TRIGGER_FEATURES] = TRIGGER_VALUE
    return Xt


def poison_client_data(X, y, source_class, target_class, frac=0.5, seed=0):
    """Return (X_poison, y_poison): a fraction of source-class samples get
    the trigger and are relabeled to target_class, mixed with clean data."""
    import numpy as _np
    rng = _np.random.default_rng(seed)
    src_idx = _np.where(y == source_class)[0]
    n_pois = int(len(src_idx) * frac)
    pois_idx = rng.choice(src_idx, n_pois, replace=False) if n_pois > 0 else _np.array([], int)
    Xp = X.copy()
    yp = y.copy()
    if len(pois_idx) > 0:
        Xp[pois_idx, :TRIGGER_FEATURES] = TRIGGER_VALUE
        yp[pois_idx] = target_class
    return Xp, yp


def backdoor_asr(model, X_test, y_test, source_class, target_class, device="cpu"):
    """Attack Success Rate: of source-class test samples WITH trigger,
    fraction predicted as target_class."""
    import numpy as _np
    import torch as _t

    from syprfl.utils.metrics import predict
    src_idx = _np.where(y_test == source_class)[0]
    if len(src_idx) == 0:
        return 0.0
    Xtrig = apply_trigger(X_test[src_idx])
    preds = predict(model, _t.from_numpy(Xtrig).float(), 512, device)
    return float((preds == target_class).mean())
