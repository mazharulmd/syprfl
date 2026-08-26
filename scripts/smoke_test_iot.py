"""Smoke test the Bot-IoT and TON-IoT loaders."""
from collections import Counter

import numpy as np

from syprfl.data.botiot import CLASS_NAMES as BOT_NAMES
from syprfl.data.botiot import BotIoTConfig, load_botiot
from syprfl.data.toniot import CLASS_NAMES as TON_NAMES
from syprfl.data.toniot import TONIoTConfig, load_toniot
from syprfl.utils.logging import get_logger

logger = get_logger(__name__)


def summarize(name, X, y, names_map):
    logger.info("=" * 50)
    logger.info("%s", name)
    logger.info("X shape: %s | y shape: %s", X.shape, y.shape)
    logger.info("classes: %d | X range [%.3f, %.3f]", len(np.unique(y)), X.min(), X.max())
    logger.info("NaN: %s | Inf: %s", np.isnan(X).any(), np.isinf(X).any())
    c = Counter(y.tolist())
    for cid in sorted(c):
        logger.info("   %2d %-16s: %d", cid, names_map.get(cid, "?"), c[cid])


def main():
    logger.info("### TON-IoT (smaller, do first) ###")
    Xt, yt, ft = load_toniot(TONIoTConfig(subsample_per_class=2000))
    summarize("TON-IoT", Xt, yt, TON_NAMES)

    logger.info("### Bot-IoT (streams big files, slower) ###")
    Xb, yb, fb = load_botiot(BotIoTConfig(subsample_per_class=2000))
    summarize("Bot-IoT", Xb, yb, BOT_NAMES)

    logger.info("Both loaders PASSED")


if __name__ == "__main__":
    main()
