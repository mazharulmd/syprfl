"""Quick sanity check: load N-BaIoT and print summary statistics."""
from collections import Counter

import numpy as np

from syprfl.data.nbaiot import NUM_CLASSES, NBaIoTConfig, load_nbaiot
from syprfl.utils.logging import get_logger
from syprfl.utils.preprocessing import fit_scaler, transform_features
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def main() -> None:
    set_seed(42)
    cfg = NBaIoTConfig(subsample_per_class=2_000)
    X, y, feature_names = load_nbaiot(cfg)

    logger.info("-" * 60)
    logger.info("Smoke test — N-BaIoT")
    logger.info("-" * 60)
    logger.info("X shape:       %s", X.shape)
    logger.info("y shape:       %s", y.shape)
    logger.info("n features:    %d", len(feature_names))
    logger.info("n classes:     %d (expected %d)", len(np.unique(y)), NUM_CLASSES)
    logger.info("dtype X / y:   %s / %s", X.dtype, y.dtype)
    logger.info("X range (raw): [%.4f, %.4f]", X.min(), X.max())
    logger.info("X has NaN?:    %s", np.isnan(X).any())
    logger.info("X has Inf?:    %s", np.isinf(X).any())

    counts = Counter(y.tolist())
    logger.info("Class distribution:")
    for cls in sorted(counts):
        logger.info("    class %2d: %d samples", cls, counts[cls])

    # Test preprocessing
    logger.info("-" * 60)
    logger.info("Testing StandardScaler...")
    scaler = fit_scaler(X, method="standard")
    X_scaled = transform_features(X, scaler)
    logger.info("X range (scaled): [%.4f, %.4f]", X_scaled.min(), X_scaled.max())
    logger.info("X mean (scaled):  %.4f", X_scaled.mean())
    logger.info("X std (scaled):   %.4f", X_scaled.std())
    logger.info("X_scaled dtype:   %s", X_scaled.dtype)

    assert X.shape[0] == y.shape[0], "X/y row mismatch!"
    assert not np.isnan(X).any(), "NaNs in features"
    assert not np.isinf(X).any(), "Infs in features"
    assert not np.isnan(X_scaled).any(), "NaNs in scaled features"
    assert not np.isinf(X_scaled).any(), "Infs in scaled features"

    logger.info("Smoke test PASSED ✓")


if __name__ == "__main__":
    main()
