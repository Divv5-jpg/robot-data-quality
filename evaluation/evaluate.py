"""Evaluate a trained policy using a fixed set of start states."""
import argparse
import os
import json
import numpy as np
import torch
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data_collection.task_env import PickPlaceEnv
from training.models import BCModel, Actor

DEFAULT_STATES = "data/eval_start_states.npz"


def load_policy(model_type, ckpt, state_dim=7, action_dim=3):
    if model_type == "bc":
        m = BCModel(state_dim, action_dim)
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    elif model_type == "rl":
        m = Actor(state_dim, action_dim)
        sd = torch.load(ckpt, map_location="cpu")
        m.load_state_dict(sd["actor"] if "actor" in sd else sd)
    else:
        raise ValueError(model_type)
    m.eval()
    return m


def load_eval_states(states_path=DEFAULT_STATES):
    data = np.load(states_path)
    return data["states"].astype(np.float32)


def evaluate(model_type, ckpt, episodes=None, states_path=DEFAULT_STATES, metadata=None):
    states = load_eval_states(states_path)
    if episodes is not None:
        states = states[:episodes]
    policy = load_policy(model_type, ckpt)
    env = PickPlaceEnv(seed=0)
    succs = []
    returns = []
    for st0 in states:
        s = env.reset_from_state(st0)
        total = 0.0
        done = False
        while not done:
            with torch.no_grad():
                a = policy(torch.tensor(s, dtype=torch.float32).unsqueeze(0)).numpy()[0]
            a = np.clip(a, -1.0, 1.0)
            s, r, done, info = env.step(a)
            total += r
        succs.append(1.0 if info.get("success") else 0.0)
        returns.append(total)
    res = {
        "success_rate": float(np.mean(succs)),
        "mean_return": float(np.mean(returns)),
        "episodes": int(len(states)),
        "eval_states": states_path,
    }
    if metadata:
        res.update(metadata)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=["bc", "rl"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--states", type=str, default=DEFAULT_STATES)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    res = evaluate(args.type, args.ckpt, args.episodes, args.states)
    print(json.dumps(res, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
