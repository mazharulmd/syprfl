"""Helpers to flatten client deltas into vectors and back.

Robust aggregation rules (Krum, Median, etc.) operate on flat parameter
vectors. These helpers convert between the dict form used by the FL loop
and a flat (n_clients x d) matrix, preserving only float tensors (integer
buffers like num_batches_tracked are passed through unchanged from the
first client).
"""
from __future__ import annotations

import torch


def delta_to_vector(delta):
    """Flatten the float tensors of a delta dict into a single 1-D vector."""
    parts = [v.flatten().float() for v in delta.values() if v.dtype.is_floating_point]
    return torch.cat(parts)


def stack_deltas(client_deltas):
    """Return an (n_clients x d) float matrix of flattened deltas."""
    return torch.stack([delta_to_vector(d) for d in client_deltas], dim=0)


def vector_to_delta(vec, reference_delta):
    """Inverse of delta_to_vector: rebuild a delta dict shaped like reference.

    Integer buffers are copied from reference_delta unchanged.
    """
    out = {}
    offset = 0
    for k, v in reference_delta.items():
        if v.dtype.is_floating_point:
            n = v.numel()
            out[k] = vec[offset:offset + n].view_as(v).clone()
            offset += n
        else:
            out[k] = v.clone()
    return out
