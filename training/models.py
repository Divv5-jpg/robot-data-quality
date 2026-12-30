import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim, out_dim, hidden=(256, 256), activation=nn.ReLU):
    layers = []
    dims = [in_dim] + list(hidden)
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(activation())
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim, action_dim, hidden)
    def forward(self, s):
        return torch.tanh(self.net(s))


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim + action_dim, 1, hidden)
    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)


class BCModel(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim, action_dim, hidden)
    def forward(self, s):
        return torch.tanh(self.net(s))
