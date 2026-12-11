"""Checks for the DQN wrapper code (training quality itself is measured by the scripts, not here)."""
import numpy as np
import pytest
import torch

from abr import config
from abr.dqn import REWARD_SCALE, DQNPlayer, ScaledReward, ValCheckpoint, make_dqn
from tests.test_env import constant_trace, simple_env
from abr.env import ABREnv
from tests.test_env import IDEAL_SIZES

torch.set_num_threads(1)


def small_env():
    return ABREnv([constant_trace(2.0)], video_sizes=IDEAL_SIZES, random_start=True, rtt=0.0, payload_fraction=1.0)


def test_reward_is_scaled_but_env_unchanged():
    raw, scaled = small_env(), ScaledReward(small_env())
    raw.reset(seed=0), scaled.reset(seed=0)
    r_raw = raw.step(3)[1]
    r_scaled = scaled.step(3)[1]
    assert r_scaled == pytest.approx(r_raw * REWARD_SCALE)


def test_short_training_runs_and_policy_is_deterministic():
    model = make_dqn(ScaledReward(small_env()), seed=0, learning_starts=100, buffer_size=5000)
    model.learn(1000)
    player = DQNPlayer(model)
    env = simple_env(constant_trace(2.0))
    obs, _ = env.reset(options={"trace_idx": 0})
    a1, a2 = player.act_obs(obs), player.act_obs(obs)
    assert a1 == a2 and 0 <= a1 < config.NUM_BITRATES


def test_checkpoint_saves_best(tmp_path):
    scores = iter([0.1, 0.5, 0.3])
    cb = ValCheckpoint(lambda m: next(scores), every=200, save_path=tmp_path / "best", log=lambda *a: None)
    model = make_dqn(ScaledReward(small_env()), seed=0, learning_starts=100, buffer_size=5000)
    model.learn(600, callback=cb)
    assert [h["val_qoe_per_chunk"] for h in cb.history] == [0.1, 0.5, 0.3]
    assert cb.best == 0.5 and (tmp_path / "best.zip").exists()
