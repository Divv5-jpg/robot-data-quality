"""Run the multi-seed experiment: BC and IQL on raw, filtered, random data."""
import os
import sys
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATASETS = {
    "raw": "data/raw.h5",
    "filtered": "data/high_quality.h5",
    "random": "data/random_removal.h5",
}
METHODS = ["bc", "iql"]
SEEDS = [0, 1, 2]
EVAL_STATES = "data/eval_start_states.npz"


def worker(job):
    import torch
    torch.set_num_threads(1)
    from training.bc_train import train as bc_train
    from training.iql_train import train as iql_train
    from evaluation.evaluate import evaluate

    method, dataset, seed = job
    out_path = os.path.join("results", "fixed", f"{method}_{dataset}_seed{seed}.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            return job, json.load(f)

    ds_path = DATASETS[dataset]
    ckpt_dir = os.path.join("checkpoints", "fixed", f"{method}_{dataset}_seed{seed}")
    if method == "bc":
        bc_train(ds_path, ckpt_dir, epochs=20, batch_size=256, lr=1e-3, seed=seed)
        ckpt = os.path.join(ckpt_dir, "bc.pt")
        mtype = "bc"
    else:
        iql_train(ds_path, ckpt_dir, steps=5000, batch_size=256, lr=3e-4,
                  beta=1.0, tau=0.7, seed=seed)
        ckpt = os.path.join(ckpt_dir, "rl.pt")
        mtype = "rl"

    res = evaluate(mtype, ckpt, episodes=100, states_path=EVAL_STATES,
                   metadata={"method": method, "dataset": dataset, "seed": seed,
                             "checkpoint": ckpt})
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    return job, res


def main():
    jobs = [(m, d, s) for m in METHODS for d in DATASETS for s in SEEDS]
    print(f"Running {len(jobs)} jobs")
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(worker, j): j for j in jobs}
        for fut in as_completed(futs):
            j = futs[fut]
            try:
                _, res = fut.result()
                print(f"done {j} success_rate={res['success_rate']:.3f} "
                      f"mean_return={res['mean_return']:.3f}", flush=True)
            except Exception as e:
                print(f"FAILED {j}: {e}", flush=True)


if __name__ == "__main__":
    main()
