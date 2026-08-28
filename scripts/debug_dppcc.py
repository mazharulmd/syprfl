import traceback
import numpy as np
import torch
from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.seeding import set_seed
from syprfl.defenses.dppcc import DPPCC
from syprfl.defenses._flatten import delta_to_vector

set_seed(1)
d = prepare_dataset("botiot", subsample_per_class=2000, seed=1)
sh = partition_dirichlet(d.y_train, 10, alpha=0.5, seed=1)

# run ONE round manually and capture deltas
model = __import__('syprfl.models.mlp', fromlist=['build_mlp']).build_mlp(in_dim=d.n_features, n_classes=d.n_classes)
from syprfl.fl.client import Client
from syprfl.fl.server import Server, fedavg_aggregate

clients = [Client(cid, d.X_train[idx], d.y_train[idx], 64, 2, 0.01, "cpu") for cid, idx in enumerate(sh)]
server = Server(model, fedavg_aggregate, global_lr=1.0, device="cpu")

# just one round
gmodel = server.get_global_model()
deltas = [c.local_train(gmodel) for c in clients]

# Now feed to DPPCC directly
dp = DPPCC(k=64, clip_C=50.0, noise_sigma=0.5, gamma=1.5)
try:
    w, flagged, info = dp.detect(deltas)
    print("OK", flagged, info)
except Exception:
    traceback.print_exc()

# Let's see what the projections look like
from syprfl.defenses.dppcc import make_projection, project_updates
d_full = delta_to_vector(deltas[0]).shape[0]
dp._ensure_pi(d_full)
rng = np.random.default_rng(1)
P = project_updates(deltas, dp.Pi, dp.clip_C, dp.noise_sigma, rng)
print("P shape:", P.shape)
print("P rank:", np.linalg.matrix_rank(P))
print("Any NaN?", np.any(np.isnan(P)))
print("Any Inf?", np.any(np.isinf(P)))
print("Min pairwise dist:", np.min(np.sqrt(((P[:,None,:]-P[None,:,:])**2).sum(-1) + np.eye(10)*1e9)))
