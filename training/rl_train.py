"""Train TD3+BC (offline RL) on a dataset."""
import argparse
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from training.models import Actor, Critic
from training.dataset import load_transitions


def train(dataset_path, out_dir, steps=20000, batch_size=256, lr=3e-4, gamma=0.99,
          tau=0.005, policy_noise=0.2, noise_clip=0.5, policy_delay=2, alpha=2.5, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_transitions(dataset_path)
    S = data["states"]; A = data["actions"]; R = data["rewards"]
    SP = data["next_states"]; D = data["dones"]
    N = len(S)
    state_dim = S.shape[1]; action_dim = A.shape[1]

    actor = Actor(state_dim, action_dim)
    actor_t = Actor(state_dim, action_dim)
    actor_t.load_state_dict(actor.state_dict())
    c1 = Critic(state_dim, action_dim); c2 = Critic(state_dim, action_dim)
    c1_t = Critic(state_dim, action_dim); c2_t = Critic(state_dim, action_dim)
    c1_t.load_state_dict(c1.state_dict()); c2_t.load_state_dict(c2.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=lr)

    losses = {"critic": [], "actor": []}
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,))
        s = S[idx]; a = A[idx]; r = R[idx]; sp = SP[idx]; d = D[idx]

        with torch.no_grad():
            noise = (torch.randn_like(a) * policy_noise).clamp(-noise_clip, noise_clip)
            a2 = (actor_t(sp) + noise).clamp(-1, 1)
            q1t = c1_t(sp, a2); q2t = c2_t(sp, a2)
            qt = torch.min(q1t, q2t)
            target = r + gamma * (1 - d) * qt

        q1 = c1(s, a); q2 = c2(s, a)
        closs = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        opt_c.zero_grad(); closs.backward(); opt_c.step()

        if step % policy_delay == 0:
            pi = actor(s)
            q_pi = c1(s, pi)
            # lambda scaling
            with torch.no_grad():
                q_data = c1(s, a)
                lam = alpha / (q_data.abs().mean() + 1e-6)
            aloss = -q_pi.mean() + lam * F.mse_loss(pi, a)
            opt_a.zero_grad(); aloss.backward(); opt_a.step()
            # soft update targets
            with torch.no_grad():
                for p, pt in zip(actor.parameters(), actor_t.parameters()):
                    pt.data.lerp_(p.data, tau)
                for p, pt in zip(c1.parameters(), c1_t.parameters()):
                    pt.data.lerp_(p.data, tau)
                for p, pt in zip(c2.parameters(), c2_t.parameters()):
                    pt.data.lerp_(p.data, tau)
            losses["critic"].append(float(closs.item()))
            losses["actor"].append(float(aloss.item()))

        if step % 1000 == 0:
            print(f"step {step}/{steps} critic={losses['critic'][-1]:.4f} actor={losses['actor'][-1]:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    torch.save({"actor": actor.state_dict()}, os.path.join(out_dir, "rl.pt"))
    with open(os.path.join(out_dir, "rl_losses.json"), "w") as f:
        json.dump(losses, f)
    print("saved", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--alpha", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(args.data, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr, alpha=args.alpha, seed=args.seed)
