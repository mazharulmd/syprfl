"""Classification metrics."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score


def predict(model, X: torch.Tensor, batch_size: int = 1024, device: str = "cpu") -> np.ndarray:
    """Run model on X and return predicted class indices."""
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch_size):
            batch = X[i : i + batch_size].to(device)
            logits = model(batch)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return a dict of headline metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Human-readable per-class precision/recall/F1 table."""
    return classification_report(y_true, y_pred, zero_division=0, digits=4)
