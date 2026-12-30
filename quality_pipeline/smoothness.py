"""Motion smoothness scoring for an episode trajectory."""
import numpy as np


def compute_jerk(states):
    """states: (T, D) with positions in first 2 cols. Returns RMS jerk."""
    pos = states[:, :2].astype(float)
    if len(pos) < 4:
        return float("inf")
    vel = np.diff(pos, axis=0)
    acc = np.diff(vel, axis=0)
    jerk = np.diff(acc, axis=0)
    if len(jerk) == 0:
        return 0.0
    return float(np.sqrt(np.mean(jerk ** 2)))


def velocity_spikes(states, threshold=0.25):
    pos = states[:, :2].astype(float)
    if len(pos) < 2:
        return 0
    vel = np.diff(pos, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    if len(speed) < 2:
        return 0
    dv = np.abs(np.diff(speed))
    return int(np.sum(dv > threshold))


def smoothness_score(states):
    j = compute_jerk(states)
    if not np.isfinite(j):
        return 0.0
    return float(1.0 / (1.0 + j))


def action_magnitude(actions):
    return float(np.mean(np.linalg.norm(actions, axis=1))) if len(actions) else 0.0
