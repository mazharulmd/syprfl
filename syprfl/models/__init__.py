"""Model architectures and the architecture registry.

Every experiment path takes an ``arch`` name and goes through
:func:`build_model`, so adding an architecture to the study is a config
change rather than a code change (Reviewer 2, comment 6).
"""
from syprfl.models.cnn1d import CNN1D, build_cnn1d
from syprfl.models.gru import GRUClassifier, build_gru
from syprfl.models.mlp import MLP, build_mlp

MODEL_BUILDERS = {
    "mlp": build_mlp,
    "cnn1d": build_cnn1d,
    "gru": build_gru,
}


def build_model(arch: str, in_dim: int, n_classes: int):
    """Build one of the registered architectures by name."""
    arch = (arch or "mlp").lower()
    if arch not in MODEL_BUILDERS:
        raise ValueError(f"Unknown arch {arch!r}. Choose from "
                         f"{list(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[arch](in_dim, n_classes)


def model_dimension(arch: str, in_dim: int, n_classes: int) -> int:
    """Flattened float-parameter count ``d`` of an architecture."""
    model = build_model(arch, in_dim, n_classes)
    return sum(v.numel() for v in model.state_dict().values()
               if v.dtype.is_floating_point)


__all__ = ["MLP", "build_mlp", "CNN1D", "build_cnn1d", "GRUClassifier",
           "build_gru", "MODEL_BUILDERS", "build_model", "model_dimension"]
