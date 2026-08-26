"""Unit test: MLP builds, forwards, has expected parameter count."""
import torch

from syprfl.models.mlp import build_mlp


def test_mlp_smoke():
    model = build_mlp(in_dim=115, n_classes=11)

    # Forward
    x = torch.randn(8, 115)
    y = model(x)
    assert y.shape == (8, 11), f"expected (8,11), got {y.shape}"

    # Parameter count: 256-128-64 hidden -> approx 72K params with BN
    n_params = model.num_parameters
    assert 60_000 < n_params < 90_000, f"expected ~60K-90K params, got {n_params}"

    # Backward
    loss = y.sum()
    loss.backward()

    print(f"MLP smoke test PASSED. Parameters: {n_params}")


if __name__ == "__main__":
    test_mlp_smoke()
