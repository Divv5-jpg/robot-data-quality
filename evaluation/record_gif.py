"""Record a short GIF of a successful rollout from a trained policy."""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data_collection.task_env import PickPlaceEnv
from evaluation.evaluate import load_policy, load_eval_states


def rollout(policy, st0):
    env = PickPlaceEnv(seed=0)
    s = env.reset_from_state(st0)
    frames = []

    def record():
        frames.append({
            "g": env.gripper.copy(), "o": env.obj.copy(),
            "t": env.target.copy(), "holding": env.holding,
            "open": env.gripper_open,
        })

    record()
    done = False
    info = {"success": False}
    while not done:
        with torch.no_grad():
            a = policy(torch.tensor(s, dtype=torch.float32).unsqueeze(0)).numpy()[0]
        a = np.clip(a, -1.0, 1.0)
        s, r, done, info = env.step(a)
        record()
    return frames, bool(info.get("success", False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=["bc", "rl"], default="rl")
    ap.add_argument("--ckpt", type=str, default="checkpoints/fixed/iql_filtered_seed0/rl.pt")
    ap.add_argument("--states", type=str, default="data/eval_start_states.npz")
    ap.add_argument("--out", type=str, default="report/rollout_filtered.gif")
    ap.add_argument("--max_tries", type=int, default=10)
    args = ap.parse_args()

    policy = load_policy(args.type, args.ckpt)
    states = load_eval_states(args.states)
    chosen = None
    for i in range(min(args.max_tries, len(states))):
        frames, success = rollout(policy, states[i])
        if success:
            chosen = (i, frames)
            break
    if chosen is None:
        raise RuntimeError("No successful rollout found in the first tries.")

    idx, frames = chosen
    fig, ax = plt.subplots(figsize=(4.5, 4.5))

    def draw(f):
        ax.clear()
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.scatter([f["t"][0]], [f["t"][1]], marker="*", s=200, c="red", label="target")
        ax.scatter([f["o"][0]], [f["o"][1]], marker="o", s=120, c="tab:blue", label="object")
        ax.scatter([f["g"][0]], [f["g"][1]], marker="s", s=100,
                   c="none" if f["open"] > 0.5 else "black",
                   edgecolors="black", label="gripper")
        if f["holding"]:
            ax.plot([f["g"][0], f["o"][0]], [f["g"][1], f["o"][1]], "k-", lw=1)
        ax.set_title("Filtered-data policy rollout")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    writer = PillowWriter(fps=8)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with writer.saving(fig, args.out, dpi=90):
        for i, f in enumerate(frames):
            draw(f)
            writer.grab_frame()
    plt.close(fig)
    print(f"Saved {args.out} from eval start state index {idx} "
          f"with {len(frames)} frames (success=True).")


if __name__ == "__main__":
    main()
