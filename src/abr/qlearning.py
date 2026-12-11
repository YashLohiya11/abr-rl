r"""Tabular Q-learning, written from scratch (no RL library).

The agent keeps a table Q[state, action] = "how much total future reward do I expect if I pick this
quality in this situation and play well afterwards". It learns the table by trial and error:

    Q[s, a] <- Q[s, a] + alpha * ( r + gamma * max_a' Q[s', a'] - Q[s, a] )
                                   \_______ target ________/
    (the Q-learning update, a sample of the Bellman optimality equation)

A table needs a small number of states, so the 25-number state is reduced to 3 rounded numbers:
    last quality (6 values) x buffer level (9 bins) x estimated speed (9 bins) = 486 states.
Exploration: epsilon-greedy (with probability epsilon pick a random quality, else the best known one),
epsilon falls from 1.0 to 0.05 during training.
Learning rate: constant 0.1. (A shrinking rate, 1 / visits^0.6, was tried and did not help.)
Because the greedy policy can still swing between checkpoints, training keeps the Q-table that
scored best on the VALIDATION videos, not simply the last one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from abr import config

BUFFER_EDGES_S = [2, 4, 6, 8, 10, 15, 20, 30]                 # -> 9 buffer bins
SPEED_EDGES_MBPS = [0.3, 0.5, 0.75, 1.0, 1.25, 1.6, 2.0, 3.0]  # -> 9 speed bins (around the bitrate ladder)
N_STATES = config.NUM_BITRATES * (len(BUFFER_EDGES_S) + 1) * (len(SPEED_EDGES_MBPS) + 1)


def speed_estimate(env) -> float:
    """Harmonic mean of the last 5 measured download speeds (Mbps), 0 before the first chunk."""
    past = env.past_throughput[-5:]
    past = past[past > 0]
    return 0.0 if len(past) == 0 else len(past) / np.sum(1.0 / past)


def discretize(env) -> int:
    """Turn the environment's current situation into one of N_STATES table rows."""
    b = int(np.searchsorted(BUFFER_EDGES_S, env.buffer, side="right"))
    v = int(np.searchsorted(SPEED_EDGES_MBPS, speed_estimate(env), side="right"))
    n_b, n_v = len(BUFFER_EDGES_S) + 1, len(SPEED_EDGES_MBPS) + 1
    return (env.last_quality * n_b + b) * n_v + v


@dataclass
class QLearningConfig:
    episodes: int = 20000
    alpha: float = 0.1          # learning rate: how far each update moves Q towards the target
    alpha_decay: bool = False   # True: alpha = max(alpha_min, 1 / (visits of (s,a))^0.6), shrinking
                                # as a state-action pair is seen more, so the table settles
    alpha_min: float = 0.01
    gamma: float = 0.99         # discount: how much future chunks count
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.7   # epsilon reaches eps_end after 70% of the episodes
    eval_every: int = 1000      # evaluate the greedy policy on validation this often
    seed: int = config.SEED


@dataclass
class QLearningAgent:
    q: np.ndarray = field(default_factory=lambda: np.zeros((N_STATES, config.NUM_BITRATES)))
    visits: np.ndarray = field(default_factory=lambda: np.zeros((N_STATES, config.NUM_BITRATES), dtype=np.int64))
    name: str = "q-learning"

    def greedy(self, state: int) -> int:
        return int(np.argmax(self.q[state]))       # ties -> lowest quality (safe default)

    def act(self, env) -> int:
        """Greedy action, for evaluation (same interface as the rule-based players)."""
        return self.greedy(discretize(env))

    def reset(self):
        pass

    def update(self, s: int, a: int, r: float, s_next: int, done: bool, alpha: float, gamma: float) -> float:
        """One Q-learning update. Returns the TD error (target - old estimate)."""
        target = r if done else r + gamma * self.q[s_next].max()
        td_error = target - self.q[s, a]
        self.q[s, a] += alpha * td_error
        self.visits[s, a] += 1
        return td_error

    def save(self, path):
        np.savez(path, q=self.q, visits=self.visits)

    @classmethod
    def load(cls, path) -> "QLearningAgent":
        data = np.load(path)
        return cls(q=data["q"], visits=data["visits"])


def epsilon_at(episode: int, cfg: QLearningConfig) -> float:
    frac = min(episode / (cfg.episodes * cfg.eps_decay_fraction), 1.0)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def train(train_env, cfg: QLearningConfig, evaluate_fn=None, log=print):
    """Train on `train_env`. Every cfg.eval_every episodes, `evaluate_fn(agent) -> score` (validation)
    is called; the table with the best validation score is kept (model selection on val, never test).
    Returns (best_agent, history rows)."""
    rng = np.random.default_rng(cfg.seed)
    agent = QLearningAgent()
    best_agent, best_score = None, -np.inf
    history, returns = [], []
    train_env.reset(seed=cfg.seed)                 # seeds the env's own random generator once
    for ep in range(1, cfg.episodes + 1):
        eps = epsilon_at(ep, cfg)
        train_env.reset()
        s, done, total = discretize(train_env), False, 0.0
        while not done:
            a = int(rng.integers(config.NUM_BITRATES)) if rng.random() < eps else agent.greedy(s)
            _, r, done, _, _ = train_env.step(a)
            s_next = discretize(train_env)
            alpha = max(cfg.alpha_min, (agent.visits[s, a] + 1) ** -0.6) if cfg.alpha_decay else cfg.alpha
            agent.update(s, a, r, s_next, done, alpha, cfg.gamma)
            s, total = s_next, total + r
        returns.append(total / config.NUM_CHUNKS)
        if evaluate_fn and ep % cfg.eval_every == 0:
            score = evaluate_fn(agent)
            row = {"episode": ep, "epsilon": round(eps, 3),
                   "train_qoe_per_chunk": float(np.mean(returns[-cfg.eval_every:])),
                   "val_qoe_per_chunk": score, "states_visited": int((agent.visits.sum(1) > 0).sum())}
            history.append(row)
            if score > best_score:
                best_score = score
                best_agent = QLearningAgent(q=agent.q.copy(), visits=agent.visits.copy())
            log(f"  ep {ep:6d}  eps {eps:.2f}  train {row['train_qoe_per_chunk']:+.3f}  "
                f"val {score:+.3f}  states seen {row['states_visited']}/{N_STATES}")
    return (best_agent or agent), history
