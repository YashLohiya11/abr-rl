"""Checks for the from-scratch Q-learning agent."""
import numpy as np
import pytest

from abr import config
from abr.qlearning import (N_STATES, QLearningAgent, QLearningConfig, discretize, epsilon_at,
                           speed_estimate, train)
from tests.test_env import IDEAL_SIZES, constant_trace, simple_env
from abr.env import ABREnv


def test_update_matches_the_formula_by_hand():
    """Q(s,a) = 0, r = 1, max Q(s') = 2, alpha 0.5, gamma 0.9:
    target = 1 + 0.9*2 = 2.8, TD error = 2.8, new Q = 0 + 0.5*2.8 = 1.4"""
    agent = QLearningAgent()
    agent.q[7] = [0, 2, 1, 0, 0, 0]
    td = agent.update(s=3, a=4, r=1.0, s_next=7, done=False, alpha=0.5, gamma=0.9)
    assert td == pytest.approx(2.8)
    assert agent.q[3, 4] == pytest.approx(1.4)
    # at the end of a video there is no future: target = r
    agent.update(s=3, a=4, r=1.0, s_next=7, done=True, alpha=0.5, gamma=0.9)
    assert agent.q[3, 4] == pytest.approx(1.4 + 0.5 * (1.0 - 1.4))


def test_discretize_covers_every_state_exactly_once():
    env = simple_env(constant_trace(1.0))
    seen = set()
    for q in range(config.NUM_BITRATES):
        for b in [0, 3, 5, 7, 9, 12, 17, 25, 50]:                  # one value per buffer bin
            for v in [0.1, 0.4, 0.6, 0.9, 1.1, 1.4, 1.8, 2.5, 5]:   # one value per speed bin
                env.last_quality, env.buffer = q, float(b)
                env.past_throughput = np.full(config.HISTORY_LEN, v)
                seen.add(discretize(env))
    assert seen == set(range(N_STATES))


def test_speed_estimate_is_harmonic_mean_of_last_five():
    env = simple_env(constant_trace(1.0))
    assert speed_estimate(env) == 0.0
    env.past_throughput = np.array([0, 0, 0, 9.0, 1, 1, 1, 1])
    assert speed_estimate(env) == pytest.approx(5 / (1 / 9 + 4))


def test_epsilon_schedule():
    cfg = QLearningConfig(episodes=100, eps_decay_fraction=0.5)
    assert epsilon_at(0, cfg) == pytest.approx(1.0)
    assert epsilon_at(25, cfg) == pytest.approx(0.525)
    assert epsilon_at(50, cfg) == pytest.approx(0.05) and epsilon_at(100, cfg) == pytest.approx(0.05)


def test_learns_the_best_steady_quality_on_a_steady_link():
    """On a steady 2 Mbps link the best fixed choice is 1850 kbps (score ~71.8 per video; 2850 kbps
    freezes badly). With validation-style checkpoint selection the agent should score close to it."""
    trace = constant_trace(2.0)
    train_env = ABREnv([trace], video_sizes=IDEAL_SIZES, random_start=True, rtt=0.0, payload_fraction=1.0)

    def score(agent, q=None):
        env = simple_env(trace)
        total = 0.0
        for _ in range(config.NUM_CHUNKS):
            _, r, *_ = env.step(agent.act(env) if q is None else q)
            total += r
        return total

    agent, _ = train(train_env, QLearningConfig(episodes=3000, eval_every=500, seed=0),
                     evaluate_fn=score, log=lambda *a: None)
    best_fixed = score(None, q=3)                       # always 1850 kbps
    assert score(agent) >= 0.95 * best_fixed


def test_training_is_reproducible():
    env1 = simple_env(constant_trace(1.0)); env1.random_start = True
    env2 = simple_env(constant_trace(1.0)); env2.random_start = True
    a1, _ = train(env1, QLearningConfig(episodes=200, seed=5), log=lambda *a: None)
    a2, _ = train(env2, QLearningConfig(episodes=200, seed=5), log=lambda *a: None)
    assert np.array_equal(a1.q, a2.q)


def test_save_and_load(tmp_path):
    agent = QLearningAgent()
    agent.q[1, 2] = 3.5
    agent.save(tmp_path / "q.npz")
    assert QLearningAgent.load(tmp_path / "q.npz").q[1, 2] == 3.5
