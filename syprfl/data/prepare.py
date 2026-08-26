"""Prepare and cache any of the three IoT-IDS datasets as train/test tensors.

Unified interface: prepare_dataset("nbaiot" | "toniot" | "botiot").
Loads raw once, scales, caches to .npz. All FL experiments pull from here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from syprfl.data.botiot import NUM_CLASSES as BOTIOT_CLASSES
from syprfl.data.botiot import BotIoTConfig, load_botiot
from syprfl.data.nbaiot import NUM_CLASSES as NBAIOT_CLASSES
from syprfl.data.nbaiot import NBaIoTConfig, load_nbaiot
from syprfl.data.synthetic import make_synthetic
from syprfl.data.toniot import NUM_CLASSES as TONIOT_CLASSES
from syprfl.data.toniot import TONIoTConfig, load_toniot
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

CACHE_DIR = Path.home() / "syprfl" / "data" / "processed"

SYNTHETIC_CLASSES = 6

DATASETS = {
    "nbaiot": NBAIOT_CLASSES,
    "toniot": TONIOT_CLASSES,
    "botiot": BOTIOT_CLASSES,
    # test fixture: needs no download, so tests and smoke runs work
    # offline. Never used for reported results.
    "synthetic": SYNTHETIC_CLASSES,
}


@dataclass
class PreparedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    n_features: int
    n_classes: int
    name: str


def _load_raw(name: str, subsample: int):
    if name == "nbaiot":
        return load_nbaiot(NBaIoTConfig(subsample_per_class=subsample))
    if name == "toniot":
        return load_toniot(TONIoTConfig(subsample_per_class=subsample))
    if name == "botiot":
        return load_botiot(BotIoTConfig(subsample_per_class=subsample))
    if name == "synthetic":
        X, y = make_synthetic(n_samples=max(600, subsample * SYNTHETIC_CLASSES),
                              n_classes=SYNTHETIC_CLASSES)
        return X, y, None
    raise ValueError(f"Unknown dataset '{name}'. Choose from {list(DATASETS)}")


def prepare_dataset(
    name: str,
    subsample_per_class: int = 5_000,
    test_size: float = 0.2,
    seed: int = 42,
    use_cache: bool = True,
) -> PreparedData:
    """Load, split, scale, and cache one dataset by name."""
    name = name.lower()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(DATASETS)}")

    if name == "synthetic":
        use_cache = False            # generated on demand, never cached

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{name}_sub{subsample_per_class}_seed{seed}.npz"

    if use_cache and cache_file.exists():
        logger.info("Loading cached %s from %s", name, cache_file)
        d = np.load(cache_file)
        return PreparedData(
            X_train=d["X_train"], y_train=d["y_train"],
            X_test=d["X_test"], y_test=d["y_test"],
            n_features=int(d["n_features"]), n_classes=int(d["n_classes"]),
            name=name,
        )

    logger.info("Cache miss for %s; loading raw...", name)
    X, y, _ = _load_raw(name, subsample_per_class)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    n_classes = int(max(y.max() + 1, DATASETS[name]))

    if name == "synthetic":
        return PreparedData(
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            n_features=X_train.shape[1], n_classes=n_classes,
            name=name,
        )

    np.savez_compressed(
        cache_file,
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        n_features=X_train.shape[1], n_classes=n_classes,
        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
    )
    logger.info("Cached %s -> %s", name, cache_file)

    return PreparedData(
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test,
        n_features=X_train.shape[1], n_classes=n_classes,
        name=name,
    )


# Backward-compatible alias for Stage 3 code
def prepare_nbaiot(subsample_per_class: int = 5_000, test_size: float = 0.2,
                   seed: int = 42, use_cache: bool = True) -> PreparedData:
    return prepare_dataset("nbaiot", subsample_per_class, test_size, seed, use_cache)
