"""Unit test: each attack crafts a delta that differs from honest."""
import numpy as np
import torch

from syprfl.attacks.attacks import build_attack, AttackContext, ATTACK_REGISTRY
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


def test_attacks_modify_delta():
    honest = make_honest_delta()
    ctx = AttackContext(
        round_idx=1, global_state={}, n_clients=10, n_malicious=3,
        group_id=0, group_size=3, rng=np.random.default_rng(0),
    )
    for name in ATTACK_REGISTRY:
        atk = build_attack(name)
        mal = atk.craft(honest, ctx)
        assert set(mal.keys()) == set(honest.keys()), f"{name}: key mismatch"
        diff = sum(float((mal[k].float() - honest[k].float()).abs().sum()) for k in honest)
        assert diff > 0, f"{name}: produced identical-to-honest delta"
        print(f"  {name:16s}: delta differs from honest (L1 diff={diff:.3f})")
    print("All attacks modify the update. PASSED")


if __name__ == "__main__":
    test_attacks_modify_delta()
