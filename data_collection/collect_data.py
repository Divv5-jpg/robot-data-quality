"""Collect robot demonstration trajectories in the simulated pick-and-place task.

Produces HDF5 with groups per episode: states, actions, rewards, success, length.
"""
import argparse
import os
import numpy as np
import h5py

from data_collection.task_env import PickPlaceEnv, MAX_STEPS


def expert_action(env_render):
    g = env_render["gripper"]
    o = env_render["obj"]
    t = env_render["target"]
    holding = env_render["holding"]
    if not holding:
        d = o - g
        dist = np.linalg.norm(d)
        if dist < 0.1:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)  # close
        gain = min(1.0, dist * 2.0)
        step = (d / (dist + 1e-6)) * gain * 0.8
        return np.array([step[0], step[1], -1.0], dtype=np.float32)
    else:
        d = t - g
        dist = np.linalg.norm(d)
        if dist < 0.05:
            return np.array([0.0, 0.0, -1.0])  # open
        gain = min(1.0, dist * 2.0)
        step = (d / (dist + 1e-6)) * gain * 0.8
        return np.array([step[0], step[1], -1.0], dtype=np.float32)


def run_episode(env, policy="expert", noise=0.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    s = env.reset()
    states = [s.copy()]
    actions = []
    rewards = []
    done = False
    while not done:
        r = env.render_state()
        a = expert_action(r)
        if policy == "noisy":
            a = a + rng.normal(0, noise, size=3).astype(np.float32)
            a[2] += rng.normal(0, noise)
            if rng.random() < 0.15:
                a = rng.uniform(-1, 1, size=3).astype(np.float32)
        a = np.clip(a, -1.0, 1.0)
        ns, rew, done, info = env.step(a)
        actions.append(a)
        rewards.append(rew)
        states.append(ns.copy())
    states = np.array(states[:len(actions)])
    actions = np.array(actions)
    rewards = np.array(rewards, dtype=np.float32)
    success = bool(info.get("success", False))
    return states, actions, rewards, success


def collect(num_expert=400, num_noisy=300, noise=0.4, out_path="data/trajectories.h5", seed=0):
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    all_eps = []
    for i in range(num_expert):
        env = PickPlaceEnv(seed=int(rng.integers(0, 10**6)))
        st, ac, rw, succ = run_episode(env, "expert", 0.0, rng)
        all_eps.append((st, ac, rw, succ))
    for i in range(num_noisy):
        env = PickPlaceEnv(seed=int(rng.integers(0, 10**6)))
        st, ac, rw, succ = run_episode(env, "noisy", noise, rng)
        all_eps.append((st, ac, rw, succ))

    with h5py.File(out_path, "w") as f:
        for idx, (st, ac, rw, succ) in enumerate(all_eps):
            g = f.create_group(f"episode_{idx}")
            g.create_dataset("states", data=st)
            g.create_dataset("actions", data=ac)
            g.create_dataset("rewards", data=rw)
            g.attrs["success"] = bool(succ)
            g.attrs["length"] = int(len(ac))
    print(f"Saved {len(all_eps)} episodes to {out_path}")
    succ_rate = sum(1 for e in all_eps if e[3]) / len(all_eps)
    print(f"Overall success rate: {succ_rate:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_expert", type=int, default=400)
    ap.add_argument("--num_noisy", type=int, default=300)
    ap.add_argument("--noise", type=float, default=0.4)
    ap.add_argument("--out", type=str, default="data/trajectories.h5")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    collect(args.num_expert, args.num_noisy, args.noise, args.out, args.seed)
