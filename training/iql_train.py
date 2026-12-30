"""Train IQL (Implicit Q-Learning) offline RL on a dataset.

IQL is stable offline RL: the actor is trained with advantage-weighted
behavior cloning and never queries Q on its own actions.
"""
import argparse
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from training.models import Actor, Critic, mlp
from training.dataset import load_transitions


class ValueNet(nn.Module):
    def __init__(self, state_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim, 1, hidden)
    def forward(self, s):
        return self.net(s).squeeze(-1)


def expectile_loss(diff, tau=0.7):
    weight = torch.where(diff > 0, tau, 1 - tau)
    return (weight * diff.pow(2)).mean()


def train(dataset_path, out_dir, steps=10000, batch_size=256, lr=3e-4,
          gamma=0.99, tau=0.7, beta=1.0, weight_clip=50.0, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = load_transitions(dataset_path)
    S, A, R = data["states"], data["actions"], data["rewards"]
    SP, D = data["next_states"], data["dones"]
    N = len(S)
    state_dim, action_dim = S.shape[1], A.shape[1]

    q1 = Critic(state_dim, action_dim)
    q2 = Critic(state_dim, action_dim)
    v = ValueNet(state_dim)
    actor = Actor(state_dim, action_dim)

    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=lr)
    opt_v = torch.optim.Adam(v.parameters(), lr=lr)
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)

    losses = {"q": [], "v": [], "actor": []}
    for step in range(1, steps + 1):
        idx = torch.randint(0, N, (batch_size,))
        s, a, r, sp, d = S[idx], A[idx], R[idx], SP[idx], D[idx]

        # Q target uses V(s')
        with torch.no_grad():
            q_target = r + gamma * (1 - d) * v(sp)
        q1_val = q1(s, a)
        q2_val = q2(s, a)
        q_loss = F.mse_loss(q1_val, q_target) + F.mse_loss(q2_val, q_target)
        opt_q.zero_grad(); q_loss.backward(); opt_q.step()

        # V loss: expectile regression towards min Q(s,a)
        with torch.no_grad():
            q_min = torch.min(q1_val, q2_val).detach()
        v_val = v(s)
        v_loss = expectile_loss(q_min - v_val, tau)
        opt_v.zero_grad(); v_loss.backward(); opt_v.step()

        # Actor: advantage-weighted regression to data action
        with torch.no_grad():
            adv = q_min - v_val.detach()
            weights = torch.exp(beta * adv).clamp(max=weight_clip)
        pi = actor(s)
        actor_loss = (weights * ((pi - a) ** 2).mean(dim=1)).mean()
        opt_a.zero_grad(); actor_loss.backward(); opt_a.step()

        if step % 1000 == 0:
            losses["q"].append(float(q_loss.item()))
            losses["v"].append(float(v_loss.item()))
            losses["actor"].append(float(actor_loss.item()))
            print(f"step {step}/{steps} q={losses['q'][-1]:.4f} "
                  f"v={losses['v'][-1]:.4f} actor={losses['actor'][-1]:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    torch.save({"actor": actor.state_dict()}, os.path.join(out_dir, "rl.pt"))
    with open(os.path.join(out_dir, "rl_losses.json"), "w") as f:
        json.dump(losses, f)
    print("saved", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(args.data, args.out, steps=args.steps, batch_size=args.batch,
          lr=args.lr, tau=args.tau, beta=args.beta, seed=args.seed)
