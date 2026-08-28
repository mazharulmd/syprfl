import traceback
from syprfl.data.prepare import prepare_dataset
from syprfl.data.partition import partition_dirichlet
from syprfl.fl.defended_loop import run_defended
from syprfl.utils.seeding import set_seed

def run_one(ds, seed):
    set_seed(seed)
    d = prepare_dataset(ds, subsample_per_class=2000, seed=seed)
    sh = partition_dirichlet(d.y_train, 10, alpha=0.5, seed=seed)
    try:
        h = run_defended(d, sh, defense_name="syprfl",
            defense_kwargs={"k":64,"clip_C":50.0,"noise_sigma":0.5,"gamma":1.5},
            attack_name="A2_multigroup", mal_fraction=0.3, n_groups=3,
            attack_kwargs={"scale":5.0}, n_rounds=30, batch_size=64, local_epochs=2,
            local_lr=0.01, global_lr=1.0, device="cpu", eval_every=30, seed=seed,
            a6_source=1,a6_target=0,a6_boost=3.0)
        return h[-1]["accuracy"]
    except Exception as e:
        return f"FAIL: {e}"

# serial batch of 6 (the failing ones from log)
for s in [1, 7, 42]:
    print(f"botiot/A2_multigroup seed={s}: {run_one('botiot', s)}")
    print(f"botiot/A5_mixed    seed={s}: {run_one('botiot', s)}")