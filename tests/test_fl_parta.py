"""Unit test: data prep, partitioning, and a single client train step."""
import numpy as np
import torch

from syprfl.data.prepare import prepare_nbaiot
from syprfl.data.partition import partition_iid
from syprfl.fl.client import Client
from syprfl.models.mlp import build_mlp


def test_partition_and_client():
    # Use cache if available; small subsample for speed
    data = prepare_nbaiot(subsample_per_class=2000, use_cache=True)
    print(f"Data: train={data.X_train.shape}, test={data.X_test.shape}, "
          f"classes={data.n_classes}")

    # Partition across 10 clients
    n_clients = 10
    shards = partition_iid(data.X_train.shape[0], n_clients, seed=42)
    assert len(shards) == n_clients
    total = sum(len(s) for s in shards)
    assert total == data.X_train.shape[0], "partition lost samples!"

    # Build one client from shard 0
    idx = shards[0]
    client = Client(
        client_id=0,
        X=data.X_train[idx],
        y=data.y_train[idx],
        batch_size=64, local_epochs=2, lr=0.01,
    )
    print(f"Client 0 has {client.n_samples} samples")

    # Run one local training round
    model = build_mlp(in_dim=data.n_features, n_classes=data.n_classes)
    delta = client.local_train(model)

    # Delta should have same keys as model state dict
    assert set(delta.keys()) == set(model.state_dict().keys())

    # Delta should be nonzero (training did something)
    total_change = sum(float(v.abs().sum()) for v in delta.values())
    assert total_change > 0, "delta is all zeros - training did nothing!"
    print(f"Total parameter change after local training: {total_change:.4f}")

    print("Part A smoke test PASSED")


if __name__ == "__main__":
    test_partition_and_client()
