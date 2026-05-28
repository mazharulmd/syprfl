"""Federated learning core."""
from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate
from syprfl.fl.loop import run_fedavg
