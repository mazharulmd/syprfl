"""Unit test: each attack crafts a delta that differs from honest."""
import numpy as np
import torch

from syprfl.attacks.attacks import ATTACK_REGISTRY, AttackContext, build_attack
from syprfl.models.mlp import build_mlp


def make_honest_delta():
    m = build_mlp(in_dim=20, n_classes=5)
    delta = {}
    for k, v in m.state_dict().items():
        if v.dtype.is_floating_point:
            delta[k] = torch.randn_like(v) * 0.01
        else:
            # integer buffers (e.g. BatchNorm num_batches_tracked): zero delta
            delta[k] = torch.zeros_like(v)
    return delta


def _ctx(round_idx=1):
    return AttackContext(
        round_idx=round_idx, global_state={}, n_clients=10, n_malicious=3,
        group_id=0, group_size=3, rng=np.random.default_rng(0),
    )


def _l1(mal, honest):
    return sum(float((mal[k].float() - honest[k].float()).abs().sum())
               for k in honest)


def test_attacks_modify_delta():
    """Every attack poisons its update once it is in its attacking phase.

    A7 is the exception at round 1 by construction: it spends the
    calibration window looking honest, so it is checked after the window
    in test_a7_two_phases instead.
    """
    honest = make_honest_delta()
    for name in ATTACK_REGISTRY:
        atk = build_attack(name)
        round_idx = 1
        if name == "A7_calibration":
            round_idx = atk.t_cal + 1
        mal = atk.craft(honest, _ctx(round_idx))
        assert set(mal.keys()) == set(honest.keys()), f"{name}: key mismatch"
        diff = _l1(mal, honest)
        assert diff > 0, f"{name}: produced identical-to-honest delta"


def test_a7_two_phases():
    """A7 is benign during the calibration window and hostile after it."""
    honest = make_honest_delta()
    atk = build_attack("A7_calibration", t_cal=5)
    assert _l1(atk.craft(honest, _ctx(1)), honest) == 0.0
    assert _l1(atk.craft(honest, _ctx(5)), honest) == 0.0
    assert _l1(atk.craft(honest, _ctx(6)), honest) > 0.0


def test_a7_group_members_submit_identical_calibration_updates():
    """Coordination during calibration is what drags the baseline down."""
    atk = build_attack("A7_calibration", t_cal=5)
    first = atk.craft(make_honest_delta(), _ctx(2))
    second = atk.craft(make_honest_delta(), _ctx(2))     # same round, 2nd member
    assert _l1(first, second) == 0.0


if __name__ == "__main__":
    test_attacks_modify_delta()
    test_a7_two_phases()
    test_a7_group_members_submit_identical_calibration_updates()
