"""Federated learning core."""
from syprfl.fl.client import Client
from syprfl.fl.loop import run_fedavg
from syprfl.fl.server import Server, fedavg_aggregate

__all__ = ["Client", "Server", "fedavg_aggregate", "run_fedavg"]
