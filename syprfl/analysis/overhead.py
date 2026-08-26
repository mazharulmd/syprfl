"""Per-round communication cost of each defense.

Table 7 of the paper reports latency and communication relative to
FedAvg. Reviewer 3 asked for that table to carry details and to be
verified; this module states the communication model explicitly so the
numbers can be recomputed rather than quoted.

Uplink per client, per round, in bytes:

* every defense sends the model update itself: ``4d`` (float32);
* mask-based secure aggregation adds the public-key exchange and the
  secret shares for dropout recovery, ``O(n)`` per client and independent
  of ``d`` -- with ``n <= 100`` and ``d ~ 7e4`` this is a fraction of a
  percent, which is exactly why the paper can claim ~1.03x;
* SyPrFL adds the ``k``-dimensional projection, ``4k``;
* the trust weights are public and broadcast downlink, so they do not
  enter the uplink figure.

The latency side is measured, not modelled: see
``scripts/measure_overhead.py``.
"""
from __future__ import annotations

FLOAT_BYTES = 4
PUBKEY_BYTES = 32          # X25519 public key
SHARE_BYTES = 32           # one Shamir share of a seed


def secagg_handshake_bytes(n_clients: int) -> int:
    """Per-client key-exchange and share traffic for mask-based SecAgg."""
    # one public key broadcast, plus one secret share per other client for
    # both the pairwise seed and the self-mask seed
    return PUBKEY_BYTES + 2 * SHARE_BYTES * max(0, n_clients - 1)


def uplink_bytes(defense: str, n_clients: int, d: int, k: int = 64) -> int:
    """Uplink bytes per client per round for one defense."""
    base = FLOAT_BYTES * d
    if defense == "syprfl":
        return base + FLOAT_BYTES * k + secagg_handshake_bytes(n_clients)
    if defense == "foolsgold_dp_proj":
        return base + FLOAT_BYTES * k + secagg_handshake_bytes(n_clients)
    if defense == "secagg":
        return base + secagg_handshake_bytes(n_clients)
    if defense == "peiotds":
        # client-side DP only; the paper's baseline additionally ships an
        # encrypted anomaly-detector payload, modelled here as a second
        # copy of the update
        return 2 * base
    return base


def relative_communication(defense: str, n_clients: int, d: int,
                           k: int = 64) -> float:
    """Uplink relative to FedAvg (= 1.00)."""
    return uplink_bytes(defense, n_clients, d, k) / uplink_bytes(
        "fedavg", n_clients, d, k)
