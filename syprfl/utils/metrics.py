"""Classification metrics."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report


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


def detection_scores(flagged, mal_ids) -> dict[str, float]:
    """Precision/recall/F1 of a defense's flagged set against ground truth.

    `flagged` is the set of client ids the defense suppressed this round;
    `mal_ids` is the true Sybil set from assign_sybil_groups. Uses the
    sklearn zero_division=0 convention: a denominator of zero scores 0.0.
    Returns NaNs when there are no malicious clients (clean runs), so those
    rounds can be dropped from averages rather than counted as perfect.
    """
    flagged, mal = set(flagged), set(mal_ids)
    if not mal:
        return {"precision": float("nan"), "recall": float("nan"),
                "f1": float("nan")}
    tp = len(flagged & mal)
    fp = len(flagged - mal)
    fn = len(mal - flagged)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1}
