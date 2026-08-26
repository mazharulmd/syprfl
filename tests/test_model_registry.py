"""The architecture registry (Reviewer 2, comment 6)."""
from __future__ import annotations

import pytest
import torch

from syprfl.models import MODEL_BUILDERS, build_model, model_dimension

ARCHS = list(MODEL_BUILDERS)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("in_dim,n_classes", [(115, 11), (44, 10), (46, 5)])
def test_forward_shapes(arch, in_dim, n_classes):
    model = build_model(arch, in_dim, n_classes)
    model.eval()
    out = model(torch.randn(8, in_dim))
    assert out.shape == (8, n_classes)


@pytest.mark.parametrize("arch", ARCHS)
def test_gradients_flow(arch):
    model = build_model(arch, 32, 4)
    loss = model(torch.randn(16, 32)).sum()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.parameters())


@pytest.mark.parametrize("arch", ARCHS)
def test_model_dimension_matches_state_dict(arch):
    d = model_dimension(arch, 115, 11)
    model = build_model(arch, 115, 11)
    got = sum(v.numel() for v in model.state_dict().values()
              if v.dtype.is_floating_point)
    assert d == got > 0


def test_architectures_have_genuinely_different_dimensions():
    """The generalization study is only meaningful if d actually changes."""
    dims = {a: model_dimension(a, 115, 11) for a in ARCHS}
    assert len(set(dims.values())) == len(dims)


def test_mlp_matches_the_paper_dimension():
    """Section 8.2 quotes d ~ 7.2e4 for the MLP at 115 features, 11 classes."""
    d = model_dimension("mlp", 115, 11)
    assert 6.5e4 < d < 8e4


def test_unknown_arch_is_rejected():
    with pytest.raises(ValueError, match="Unknown arch"):
        build_model("transformer", 10, 2)


def test_default_arch_is_the_mlp():
    assert model_dimension(None, 115, 11) == model_dimension("mlp", 115, 11)
