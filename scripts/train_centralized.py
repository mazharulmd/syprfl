"""Centralized (non-federated) training baseline on N-BaIoT.

Adds learning-rate scheduling and early-stopping diagnostics so we
can see whether class 4/5 confusion is fixable with more training
or is intrinsic to the feature representation.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from syprfl.data.nbaiot import NBaIoTConfig, NUM_CLASSES, load_nbaiot
from syprfl.models.mlp import build_mlp
from syprfl.utils.logging import get_logger
from syprfl.utils.metrics import compute_metrics, per_class_report, predict
from syprfl.utils.seeding import set_seed

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--subsample", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--log-dir", type=str, default=str(Path.home() / "syprfl" / "results"))
    p.add_argument("--scheduler", action="store_true",
                   help="Enable ReduceLROnPlateau scheduler")
    p.add_argument("--patience", type=int, default=3,
                   help="LR scheduler patience (epochs)")
    return p.parse_args()


def train_one_epoch(model, loader, optim, criterion, device) -> float:
    model.train()
    total_loss, n_seen = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optim.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optim.step()
        total_loss += float(loss.item()) * xb.size(0)
        n_seen += xb.size(0)
    return total_loss / max(n_seen, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Centralized training baseline on N-BaIoT")
    logger.info("=" * 60)
    logger.info("Args: %s", vars(args))

    cfg = NBaIoTConfig(subsample_per_class=args.subsample)
    X, y, _ = load_nbaiot(cfg)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed
    )
    logger.info("Train: %s, Test: %s", X_train.shape, X_test.shape)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    Xtr = torch.from_numpy(X_train); ytr = torch.from_numpy(y_train)
    Xte = torch.from_numpy(X_test);  yte = torch.from_numpy(y_test)

    train_ds = torch.utils.data.TensorDataset(Xtr, ytr)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
    )

    model = build_mlp(in_dim=X_train.shape[1], n_classes=NUM_CLASSES).to(device)
    logger.info("Model parameters: %d", model.num_parameters)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    scheduler = None
    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=args.patience,
            threshold=1e-3,
        )
        logger.info("LR scheduler: ReduceLROnPlateau enabled, patience=%d", args.patience)

    best_acc = 0.0
    best_epoch = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        y_pred = predict(model, Xte, batch_size=512, device=device)
        metrics = compute_metrics(y_test, y_pred)
        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        logger.info(
            "Epoch %2d/%d | loss=%.4f | acc=%.4f | f1_macro=%.4f | lr=%.2e | %.1fs",
            epoch, args.epochs, train_loss, metrics["accuracy"], metrics["f1_macro"],
            lr_now, dt,
        )

        if scheduler is not None:
            scheduler.step(metrics["accuracy"])

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    y_pred = predict(model, Xte, batch_size=512, device=device)
    metrics = compute_metrics(y_test, y_pred)

    logger.info("=" * 60)
    logger.info("BEST EPOCH = %d (acc=%.4f)", best_epoch, best_acc)
    logger.info("FINAL TEST METRICS")
    logger.info("=" * 60)
    for k, v in metrics.items():
        logger.info("    %-12s: %.4f", k, v)
    logger.info("\nPer-class report:\n%s", per_class_report(y_test, y_pred))

    model_path = log_dir / "centralized_mlp.pt"
    torch.save({"state_dict": model.state_dict(),
                "args": vars(args),
                "best_epoch": best_epoch,
                "best_acc": best_acc,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist()},
               model_path)
    logger.info("Saved best model -> %s", model_path)


if __name__ == "__main__":
    main()
