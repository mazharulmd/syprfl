"""TON-IoT network dataset loader (train_test_network.csv).

Single CSV, 44 columns. Multi-class target is the "type" column.

CRITICAL: drops IP/port and high-cardinality free-text columns that
leak or memorize the label.

Reference:
    Moustafa, "A new distributed architecture for evaluating AI-based
    security systems ... TON_IoT datasets," 2021.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

# attack "type" -> class id. Discovered dynamically but fixed order here
# for reproducibility. 10 classes (incl. normal).
LABEL_MAP = {
    "normal": 0,
    "backdoor": 1,
    "ddos": 2,
    "dos": 3,
    "injection": 4,
    "mitm": 5,
    "password": 6,
    "ransomware": 7,
    "scanning": 8,
    "xss": 9,
}
CLASS_NAMES = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = 10

# Identity / high-cardinality text columns to drop (leak/memorize)
DROP_COLS = [
    "src_ip", "dst_ip", "src_port", "dst_port",
    "dns_query", "ssl_subject", "ssl_issuer",
    "http_uri", "http_user_agent",
    "weird_name", "weird_addl",
    "label", "type",   # label columns
]
# Categorical features to label-encode
CAT_COLS = [
    "proto", "service", "conn_state", "http_method", "http_version",
    "ssl_version", "ssl_cipher", "http_orig_mime_types",
    "http_resp_mime_types", "weird_notice",
]


@dataclass
class TONIoTConfig:
    raw_dir: Path = Path.home() / "syprfl" / "data" / "raw" / "toniot"
    csv_name: str = "train_test_network.csv"
    subsample_per_class: int = 5_000
    clip_percentile: float = 99.9
    log_transform: bool = True


def load_toniot(cfg: TONIoTConfig | None = None):
    cfg = cfg or TONIoTConfig()
    path = Path(cfg.raw_dir) / cfg.csv_name
    if not path.exists():
        raise FileNotFoundError(f"TON-IoT CSV not found: {path}")

    logger.info("Loading TON-IoT from %s", path)
    df = pd.read_csv(path, low_memory=False)
    logger.info("TON-IoT raw: %d rows x %d cols", len(df), df.shape[1])

    if "type" not in df.columns:
        raise ValueError("'type' label column missing in TON-IoT CSV")

    df["type"] = df["type"].astype(str).str.lower().str.strip()

    # subsample per class
    rng = np.random.default_rng(42)
    parts = []
    for name, cid in LABEL_MAP.items():
        sub = df[df["type"] == name]
        if len(sub) == 0:
            logger.warning("TON-IoT: class '%s' has 0 rows", name)
            continue
        if len(sub) > cfg.subsample_per_class:
            idx = rng.choice(len(sub), cfg.subsample_per_class, replace=False)
            sub = sub.iloc[idx]
        parts.append(sub)
    df = pd.concat(parts, ignore_index=True)
    logger.info("TON-IoT after subsample: %d rows", len(df))

    y = df["type"].map(LABEL_MAP).to_numpy().astype(np.int64)

    drop = [c for c in DROP_COLS if c in df.columns]
    feats = df.drop(columns=drop)

    for c in CAT_COLS:
        if c in feats.columns:
            feats[c] = LabelEncoder().fit_transform(feats[c].astype(str))

    for c in feats.columns:
        if feats[c].dtype == object:
            feats[c] = pd.to_numeric(feats[c], errors="coerce")
    feats = feats.fillna(0.0)

    feature_names = list(feats.columns)
    X = feats.to_numpy(dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    logger.info("TON-IoT pre-transform X range: [%.4g, %.4g], %d features",
                X.min(), X.max(), X.shape[1])

    if cfg.log_transform:
        X = np.sign(X) * np.log1p(np.abs(X))
    if cfg.clip_percentile and cfg.clip_percentile < 100.0:
        lo = np.percentile(X, 100 - cfg.clip_percentile, axis=0)
        hi = np.percentile(X, cfg.clip_percentile, axis=0)
        X = np.clip(X, lo, hi)

    X = X.astype(np.float32)
    logger.info("TON-IoT final: %d rows x %d features, %d classes, range [%.4g, %.4g]",
                X.shape[0], X.shape[1], len(np.unique(y)), X.min(), X.max())
    return X, y, feature_names
