"""N-BaIoT dataset loader (10-class version).

gafgyt_tcp and gafgyt_udp are merged into a single "gafgyt_flood" class.
These two attacks are near-identical in N-BaIoT feature space (both are
gafgyt flooding attacks distinguished only by transport protocol), and
are not separable by the statistical traffic features. Merging yields a
clean 10-class problem; documented as a dataset characteristic in the paper.

Reference:
    Meidan et al., "N-BaIoT: Network-Based Detection of IoT Botnet Attacks
    Using Deep Autoencoders," IEEE Pervasive Computing, 2018.
    https://archive.ics.uci.edu/dataset/442/
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from syprfl.utils.logging import get_logger

logger = get_logger(__name__)

# Raw file-name -> merged class id (10 classes: 0..9)
# gafgyt_tcp and gafgyt_udp BOTH map to class 4 (gafgyt_flood).
LABEL_MAP: dict[str, int] = {
    "benign": 0,
    "gafgyt_combo": 1,
    "gafgyt_junk": 2,
    "gafgyt_scan": 3,
    "gafgyt_tcp": 4,        # merged
    "gafgyt_udp": 4,        # merged -> gafgyt_flood
    "mirai_ack": 5,
    "mirai_scan": 6,
    "mirai_syn": 7,
    "mirai_udp": 8,
    "mirai_udpplain": 9,
}

CLASS_NAMES: dict[int, str] = {
    0: "benign",
    1: "gafgyt_combo",
    2: "gafgyt_junk",
    3: "gafgyt_scan",
    4: "gafgyt_flood",   # merged tcp+udp
    5: "mirai_ack",
    6: "mirai_scan",
    7: "mirai_syn",
    8: "mirai_udp",
    9: "mirai_udpplain",
}
NUM_CLASSES = 10


@dataclass
class NBaIoTConfig:
    raw_dir: Path = Path.home() / "syprfl" / "data" / "raw" / "nbaiot"
    subsample_per_class: int | None = 5_000
    binary_labels: bool = False
    devices: tuple[str, ...] | None = None
    clip_percentile: float = 99.9
    log_transform: bool = True


def _iter_class_files(device_dir: Path) -> Iterable[tuple[str, Path]]:
    benign = device_dir / "benign_traffic.csv"
    if benign.exists():
        yield "benign", benign

    for family_dir, prefix in [
        (device_dir / "gafgyt_attacks", "gafgyt"),
        (device_dir / "mirai_attacks", "mirai"),
    ]:
        if not family_dir.exists():
            continue
        for csv in sorted(family_dir.glob("*.csv")):
            attack_name = csv.stem
            yield f"{prefix}_{attack_name}", csv


def _autodiscover_devices(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw N-BaIoT directory not found: {raw_dir}")
    devices = [p for p in raw_dir.iterdir() if p.is_dir()]
    if not devices:
        raise FileNotFoundError(f"No device folders found under {raw_dir}.")
    return devices


def load_nbaiot(cfg: NBaIoTConfig | None = None):
    cfg = cfg or NBaIoTConfig()
    raw_dir = Path(cfg.raw_dir)

    device_dirs = _autodiscover_devices(raw_dir)
    if cfg.devices is not None:
        wanted = set(cfg.devices)
        device_dirs = [d for d in device_dirs if d.name in wanted]

    logger.info("Found %d device folders.", len(device_dirs))

    frames = []
    feature_names = None
    rng = np.random.default_rng(seed=42)

    # subsample is applied per RAW file; since tcp+udp merge into one class,
    # the merged class will end up with up to 2x subsample. We re-balance
    # after merging (see below).
    for dev in device_dirs:
        logger.info("Loading device: %s", dev.name)
        for label_name, csv_path in _iter_class_files(dev):
            if label_name not in LABEL_MAP:
                logger.warning("Skipping unknown class %s in %s", label_name, dev.name)
                continue

            df = pd.read_csv(csv_path)

            if feature_names is None:
                feature_names = list(df.columns)
            elif list(df.columns) != feature_names:
                raise ValueError(
                    f"Column mismatch in {csv_path}. "
                    f"Expected {len(feature_names)} cols, got {len(df.columns)}."
                )

            if cfg.subsample_per_class is not None and len(df) > cfg.subsample_per_class:
                idx = rng.choice(len(df), cfg.subsample_per_class, replace=False)
                df = df.iloc[idx]

            df["__label__"] = LABEL_MAP[label_name]
            frames.append(df)

    if not frames:
        raise RuntimeError("No data loaded. Did the download succeed?")

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Combined raw dataset: %d rows x %d feature columns",
                len(combined), len(feature_names))

    y = combined["__label__"].to_numpy()
    X = combined.drop(columns=["__label__"]).to_numpy(dtype=np.float64)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    logger.info("Pre-transform X range: [%.4g, %.4g]", X.min(), X.max())

    if cfg.log_transform:
        sign = np.sign(X)
        X = sign * np.log1p(np.abs(X))
        logger.info("After log1p: X range [%.4g, %.4g]", X.min(), X.max())

    if cfg.clip_percentile is not None and cfg.clip_percentile < 100.0:
        lo_q = 100.0 - cfg.clip_percentile
        hi_q = cfg.clip_percentile
        lower = np.percentile(X, lo_q, axis=0)
        upper = np.percentile(X, hi_q, axis=0)
        X = np.clip(X, lower, upper)
        logger.info("Clipped per-feature to [%.2f, %.2f] percentile.", lo_q, hi_q)

    # Re-balance the merged class 4 down to subsample_per_class so it is not
    # double-size relative to other classes.
    if cfg.subsample_per_class is not None:
        keep_idx = []
        for c in range(NUM_CLASSES):
            c_idx = np.where(y == c)[0]
            cap = cfg.subsample_per_class
            if len(c_idx) > cap:
                c_idx = rng.choice(c_idx, cap, replace=False)
            keep_idx.append(c_idx)
        keep_idx = np.sort(np.concatenate(keep_idx))
        X = X[keep_idx]
        y = y[keep_idx]

    X = X.astype(np.float32)
    y = y.astype(np.int64)

    if cfg.binary_labels:
        y = (y != LABEL_MAP["benign"]).astype(np.int64)

    logger.info("Final dataset: %d rows x %d features, %d classes, X range [%.4g, %.4g]",
                X.shape[0], X.shape[1], len(np.unique(y)), X.min(), X.max())

    return X, y, feature_names
