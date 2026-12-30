import numpy as np
import h5py
import torch


def load_transitions(path):
    states = []
    actions = []
    rewards = []
    next_states = []
    dones = []
    with h5py.File(path, "r") as f:
        for key in f.keys():
            g = f[key]
            st = np.array(g["states"], dtype=np.float32)
            ac = np.array(g["actions"], dtype=np.float32)
            rw = np.array(g["rewards"], dtype=np.float32)
            T = len(ac)
            for t in range(T):
                s = st[t]
                a = ac[t]
                r = rw[t]
                if t + 1 < T:
                    sp = st[t + 1]
                    d = 0.0
                else:
                    sp = st[t]
                    d = 1.0
                # success bonus already in reward; if success occurred earlier, mark done? keep simple
                states.append(s)
                actions.append(a)
                rewards.append(r)
                next_states.append(sp)
                dones.append(d)
    return {
        "states": torch.tensor(np.array(states), dtype=torch.float32),
        "actions": torch.tensor(np.array(actions), dtype=torch.float32),
        "rewards": torch.tensor(np.array(rewards), dtype=torch.float32),
        "next_states": torch.tensor(np.array(next_states), dtype=torch.float32),
        "dones": torch.tensor(np.array(dones), dtype=torch.float32),
    }


def load_states_actions(path):
    S = []
    A = []
    with h5py.File(path, "r") as f:
        for key in f.keys():
            g = f[key]
            st = np.array(g["states"], dtype=np.float32)
            ac = np.array(g["actions"], dtype=np.float32)
            # align lengths
            n = min(len(st), len(ac))
            S.append(st[:n])
            A.append(ac[:n])
    S = np.concatenate(S, axis=0)
    A = np.concatenate(A, axis=0)
    return torch.tensor(S, dtype=torch.float32), torch.tensor(A, dtype=torch.float32)
