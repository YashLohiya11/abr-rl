"""DQN (Deep Q-Network) with Stable-Baselines3.

Same idea as Q-learning, but Q(s, a) comes from a small neural network instead of a table:
    input  = the full 25-number state from ABREnv (no rounding into bins)
    output = 6 numbers, one Q-value per quality
Two tricks make this stable (both built into SB3's DQN):
  - replay buffer: past (s, a, r, s') steps are stored and learned from in random batches, so
    consecutive, very similar steps don't dominate the updates
  - target network: a slowly-updated copy of the network computes the target r + gamma * max Q(s'),
    so the target doesn't move every time the network changes
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from abr import config

REWARD_SCALE = 0.1   # rewards are divided by 10 for training (a freeze can cost -80); same best policy


class ScaledReward(gym.RewardWrapper):
    def reward(self, reward):
        return reward * REWARD_SCALE


DQN_PARAMS = dict(
    policy="MlpPolicy",
    policy_kwargs=dict(net_arch=[128, 128]),
    learning_rate=1e-4,
    buffer_size=200_000,
    learning_starts=10_000,
    batch_size=64,
    gamma=0.99,
    train_freq=4,
    target_update_interval=2_000,
    exploration_fraction=0.3,
    exploration_final_eps=0.02,
)


def make_dqn(env, seed: int, **overrides) -> DQN:
    return DQN(env=env, seed=seed, verbose=0, device="cpu", **{**DQN_PARAMS, **overrides})


class DQNPlayer:
    """Greedy DQN policy with the same interface as the other players."""

    def __init__(self, model: DQN, name: str = "dqn"):
        self.model = model
        self.name = name

    def reset(self):
        pass

    def act_obs(self, obs) -> int:
        action, _ = self.model.predict(np.asarray(obs), deterministic=True)
        return int(action)


class ValCheckpoint(BaseCallback):
    """Every `every` steps, score the greedy policy on validation; save it when it is the best so far."""

    def __init__(self, evaluate_fn, every: int, save_path, log=print):
        super().__init__()
        self.evaluate_fn, self.every, self.save_path, self.log = evaluate_fn, every, save_path, log
        self.best = -np.inf
        self.history = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            score = self.evaluate_fn(self.model)
            self.history.append({"steps": self.num_timesteps, "episodes": self.num_timesteps // config.NUM_CHUNKS,
                                 "val_qoe_per_chunk": score,
                                 "epsilon": float(self.model.exploration_rate)})
            if score > self.best:
                self.best = score
                self.model.save(self.save_path)
            self.log(f"  step {self.num_timesteps:8d}  eps {self.model.exploration_rate:.2f}  "
                     f"val {score:+.3f}  best {self.best:+.3f}")
        return True
