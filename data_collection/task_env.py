"""Simple 2D pick-and-place environment used for data collection and eval.

State (7): [gx, gy, ox, oy, tx, ty, gripper_open(0/1)]
Action (3): [dx, dy, grip] in [-1, 1]
"""
import numpy as np

STATE_DIM = 7
ACTION_DIM = 3
MAX_STEPS = 80
SUCCESS_TOL = 0.08


class PickPlaceEnv:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # target and object positions
        self.obj = self.rng.uniform(-0.8, 0.8, size=2)
        self.target = self.rng.uniform(-0.8, 0.8, size=2)
        # ensure not too close
        while np.linalg.norm(self.obj - self.target) < 0.3:
            self.target = self.rng.uniform(-0.8, 0.8, size=2)
        self.gripper = np.array([0.0, 0.0])
        self.gripper_open = 1.0
        self.holding = False
        self.steps = 0
        self.done = False
        return self._state()

    def _state(self):
        return np.concatenate([self.gripper, self.obj, self.target, [self.gripper_open]]).astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        dx, dy, grip = action
        # move gripper
        self.gripper = np.clip(self.gripper + np.array([dx, dy]) * 0.1, -1.0, 1.0)
        # gripper open/close
        if grip > 0.5:
            self.gripper_open = 0.0  # close
        else:
            self.gripper_open = 1.0  # open
        # grasp logic
        dist_go = np.linalg.norm(self.gripper - self.obj)
        if self.gripper_open == 0.0 and dist_go < 0.1 and not self.holding:
            self.holding = True
        if self.gripper_open == 1.0 and self.holding:
            self.holding = False
        if self.holding:
            self.obj = self.gripper.copy()
        # success check
        success = (not self.holding) and np.linalg.norm(self.obj - self.target) < SUCCESS_TOL
        # reward
        reward = -0.01 * float(np.linalg.norm(self.obj - self.target))
        if not self.holding:
            reward -= 0.01 * float(np.linalg.norm(self.gripper - self.obj))
        # grasp bonus
        if self.gripper_open == 0.0 and dist_go < 0.1 and not getattr(self, '_was_holding', False):
            reward += 0.5
        self._was_holding = self.holding
        if success:
            reward += 1.0
            self.done = True
        self.steps += 1
        if self.steps >= MAX_STEPS:
            self.done = True
        info = {"success": bool(success)}
        return self._state(), float(reward), bool(self.done), info

    def reset_from_state(self, state):
        state = np.asarray(state, dtype=np.float32)
        self.gripper = state[0:2].copy()
        self.obj = state[2:4].copy()
        self.target = state[4:6].copy()
        self.gripper_open = float(state[6])
        self.holding = False
        self.steps = 0
        self.done = False
        self._was_holding = False
        return self._state()

    def render_state(self):
        return {
            "gripper": self.gripper.copy(),
            "obj": self.obj.copy(),
            "target": self.target.copy(),
            "holding": self.holding,
        }
