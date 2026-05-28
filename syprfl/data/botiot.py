"""Bot-IoT dataset loader.

Full Bot-IoT (74 CSVs, ~14GB, ~73M rows). We stream files and stop once
we have enough samples per class, so we never load all 14GB into memory.

CRITICAL: drops identity/timestamp columns that leak the label
(saddr, daddr, ports, MACs, timestamps, sequence IDs). Keeping them yields
fake ~99.99% accuracy and is the best-known Bot-IoT pitfall.

Reference:
    Koroniotis et al., "Towards the development of realistic botnet dataset
    in the IoT (Bot-IoT)," FGCS, 2019.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

# category -> class id (5 classes)
LABEL_MAP = {
    "Normal": 0,
    "Reconnaissance": 1,
    "DDoS": 2,
    "DoS": 3,
    "Theft": 4,
}
CLASS_NAMES = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = 5

# Columns to DROP (leak label / identity / index)
DROP_COLS = [
    "pkSeqID", "stime", "ltime", "seq",          # indices / timestamps
    "saddr", "daddr", "sport", "dport",          # IPs / ports (leak)
    "smac", "dmac", "soui", "doui", "sco", "dco", # MACs / derived (leak/empty)
    "attack", "subcategory",                      # other label columns
    # "category" is the label we use -> handled separately
]
# Categorical features to label-encode
CAT_COLS = ["flgs", "proto", "state"]


@dataclass
class BotIoTConfig:
    raw_dir: Path = Path.home() / "syprfl" / "data" / "raw" / "botiot"
    subsample_per_class: int = 5_000
    clip_percentile: float = 99.9
    log_transform: bool = True


def load_botiot(cfg: BotIoTConfig | None = None):
    cfg = cfg or BotIoTConfig()
    raw_dir = Path(cfg.raw_dir)
    files = sorted(raw_dir.glob("data_*.csv"))
    files = [f for f in files if f.name != "data_names.csv"]
    if not files:
        raise FileNotFoundError(f"No data_*.csv files in {raw_dir}")
    logger.info("Bot-IoT: %d source files found", len(files))

    target = cfg.subsample_per_class
    collected = {c: [] for c in LABEL_MAP.values()}
    counts = {c: 0 for c in LABEL_MAP.values()}

    for fi, fpath in enumerate(files):
        if all(counts[c] >= target for c in LABEL_MAP.values()):
            logger.info("All classes satisfied after %d files.", fi)
            break

        # read in chunks to bound memory
        for chunk in pd.read_csv(fpath, chunksize=200_000, low_memory=False):
            if "category" not in chunk.columns:
                raise ValueError(f"'category' column missing in {fpath.name}")
            for cat, cid in LABEL_MAP.items():
                if counts[cid] >= target:
                    continue
                sub = chunk[chunk["category"] == cat]
                if len(sub) == 0:
                    continue
                need = target - counts[cid]
                take = sub.iloc[:need].copy()
                collected[cid].append(take)
                counts[cid] += len(take)
            if all(counts[c] >= target for c in LABEL_MAP.values()):
                break
        logger.info("After file %d/%d: %s", fi + 1, len(files),
                    {CLASS_NAMES[c]: counts[c] for c in counts})

    parts = [pd.concat(v, ignore_index=True) for v in collected.values() if v]
    df = pd.concat(parts, ignore_index=True)
    logger.info("Bot-IoT combined: %d rows", len(df))

    y = df["category"].map(LABEL_MAP).to_numpy().astype(np.int64)

    drop = [c for c in (DROP_COLS + ["category"]) if c in df.columns]
    feats = df.drop(columns=drop)

    # encode categoricals
    for c in CAT_COLS:
        if c in feats.columns:
            feats[c] = LabelEncoder().fit_transform(feats[c].astype(str))

    # any remaining object columns -> coerce numeric, fill NaN with 0
    for c in feats.columns:
        if feats[c].dtype == object:
            feats[c] = pd.to_numeric(feats[c], errors="coerce")
    feats = feats.fillna(0.0)

    feature_names = list(feats.columns)
    X = feats.to_numpy(dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    logger.info("Bot-IoT pre-transform X range: [%.4g, %.4g], %d features",
                X.min(), X.max(), X.shape[1])

    if cfg.log_transform:
        X = np.sign(X) * np.log1p(np.abs(X))
    if cfg.clip_percentile and cfg.clip_percentile < 100.0:
        lo = np.percentile(X, 100 - cfg.clip_percentile, axis=0)
        hi = np.percentile(X, cfg.clip_percentile, axis=0)
        X = np.clip(X, lo, hi)

    X = X.astype(np.float32)
    logger.info("Bot-IoT final: %d rows x %d features, %d classes, range [%.4g, %.4g]",
                X.shape[0], X.shape[1], len(np.unique(y)), X.min(), X.max())
    return X, y, feature_names
