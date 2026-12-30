"""Build a fixed set of 100 evaluation start states from a new seed.

Checks that none of them matches any of the collected episode start states
(actual state comparison). Fails if any overlap is found.
"""
import argparse
import os
import sys
import numpy as np
import h5py

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data_collection.task_env import PickPlaceEnv


def load_train_start_states(path):
    with h5py.File(path, "r") as f:
        keys = sorted(f.keys(), key=lambda k: int(k.split("_")[1]))
        return np.stack([np.array(f[k]["states"][0], dtype=np.float32) for k in keys], axis=0), keys


def train_env_seeds(num_expert, num_noisy, seed=0):
    rng = np.random.default_rng(seed)
    return [int(rng.integers(0, 10**6)) for _ in range(num_expert + num_noisy)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/trajectories.h5")
    ap.add_argument("--out", type=str, default="data/eval_start_states.npz")
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--train_seed", type=int, default=0)
    ap.add_argument("--num_expert", type=int, default=400)
    ap.add_argument("--num_noisy", type=int, default=200)
    args = ap.parse_args()

    train_states, _ = load_train_start_states(args.data)
    tr_seeds = set(train_env_seeds(args.num_expert, args.num_noisy, args.train_seed))

    rng = np.random.default_rng(args.seed)
    states, env_seeds, overlaps = [], [], []
    for i in range(args.n):
        es = int(rng.integers(0, 10**6))
        env = PickPlaceEnv(seed=es)
        st = env.reset().astype(np.float32)
        match = np.any(np.all(np.isclose(train_states, st, atol=1e-6, rtol=0.0), axis=1))
        if match:
            overlaps.append(es)
        states.append(st)
        env_seeds.append(es)

    if overlaps:
        raise RuntimeError(
            f"Eval start state overlap with collected episodes for env seeds {overlaps}. "
            "Aborting; choose a different eval seed."
        )
    seed_overlap = set(env_seeds) & tr_seeds
    if seed_overlap:
        raise RuntimeError(f"Eval env seed overlap with collected seeds: {sorted(seed_overlap)}")

    states = np.array(states, dtype=np.float32)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, states=states, env_seeds=np.array(env_seeds), eval_seed=np.array([args.seed]))
    print(f"Saved {len(states)} eval start states to {args.out}")
    print(f"No overlap with {len(train_states)} collected episode start states (actual state check).")


if __name__ == "__main__":
    main()
