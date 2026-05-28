"""Feature preprocessing utilities."""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def fit_scaler(X_train: np.ndarray, method: str = "standard") -> StandardScaler | MinMaxScaler:
    """Fit a scaler on training data."""
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler method: {method}")
    
    scaler.fit(X_train)
    return scaler


def transform_features(X: np.ndarray, scaler) -> np.ndarray:
    """Transform features using a fitted scaler."""
    return scaler.transform(X).astype(np.float32)
