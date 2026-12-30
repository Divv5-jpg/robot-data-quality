"""Task success / failure labeling."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from data_collection.task_env import SUCCESS_TOL


def label_success(states, actions):
    """Determine success from final state: object near target, gripper open."""
    if len(states) == 0:
        return False
    last = states[-1]
    obj = last[2:4]
    target = last[4:6]
    gripper_open = last[6]
    dist = float(np.linalg.norm(obj - target))
    return bool(dist < SUCCESS_TOL and gripper_open > 0.5)


def label_from_flag(stored_success):
    return bool(stored_success)
