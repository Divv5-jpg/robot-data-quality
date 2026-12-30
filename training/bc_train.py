"""Train Behavior Cloning (supervised) on a dataset."""
import argparse
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from training.models import BCModel
from training.dataset import load_states_actions


def train(dataset_path, out_dir, epochs=30, batch_size=256, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    S, A = load_states_actions(dataset_path)
    ds = TensorDataset(S, A)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = BCModel(S.shape[1], A.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses = []
    for ep in range(epochs):
        ep_loss = 0.0
        n = 0
        for sb, ab in dl:
            pred = model(sb)
            loss = loss_fn(pred, ab)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(sb)
            n += len(sb)
        losses.append(ep_loss / n)
        print(f"epoch {ep+1}/{epochs} loss={losses[-1]:.5f}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "bc.pt"))
    with open(os.path.join(out_dir, "bc_losses.json"), "w") as f:
        json.dump(losses, f)
    print("saved", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train(args.data, args.out, args.epochs, args.batch, args.lr, args.seed)
