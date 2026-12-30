"""Detection of bad episodes: outliers, incomplete actions, high jerk."""
import numpy as np


def is_incomplete(states, actions, min_len=8):
    if states is None or actions is None:
        return True
    if len(states) < min_len or len(actions) < min_len:
        return True
    if len(states) != len(actions):
        return True
    if np.any(np.isnan(states)) or np.any(np.isnan(actions)):
        return True
    return False


def high_jerk(jerk, threshold):
    return bool(jerk > threshold)


def outlier_flags(feature_matrix, z_thresh=3.0):
    """feature_matrix: (N, F). Returns boolean mask of outliers per row."""
    if len(feature_matrix) == 0:
        return np.zeros(0, dtype=bool)
    mu = feature_matrix.mean(axis=0)
    sd = feature_matrix.std(axis=0) + 1e-9
    z = np.abs((feature_matrix - mu) / sd)
    return np.any(z > z_thresh, axis=1)


def detect_bad(states, actions, jerk, jerk_threshold, incomplete_min=8):
    reasons = []
    if is_incomplete(states, actions, incomplete_min):
        reasons.append("incomplete")
    if high_jerk(jerk, jerk_threshold):
        reasons.append("high_jerk")
    if np.any(np.isnan(states)) or np.any(np.isnan(actions)):
        reasons.append("nan")
    return reasons
