"""Rule-based players (no learning). They set the scores the RL agent has to beat.

Every player has the same interface:
    player.reset()            - called at the start of each video
    player.act(env) -> int    - quality index (0-5) for the next chunk

Rule-based players read the environment's raw values (buffer in seconds, speeds in Mbit/s),
which is what a real video player can measure. They never look at the future of the trace.
"""
from __future__ import annotations

import itertools

import numpy as np

from abr import config


class Player:
    name = "player"

    def reset(self):
        pass

    def act(self, env) -> int:
        raise NotImplementedError


class FixedPlayer(Player):
    """Always the same quality."""

    def __init__(self, quality: int):
        self.quality = quality
        self.name = f"always-{config.BITRATES_KBPS[quality]}"

    def act(self, env) -> int:
        return self.quality


class RandomPlayer(Player):
    """A random quality every chunk (the 'no intelligence' floor)."""
    name = "random"

    def __init__(self, seed: int = config.SEED):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass  # keep one random stream across videos so the whole run is reproducible from the seed

    def act(self, env) -> int:
        return int(self.rng.integers(config.NUM_BITRATES))


class RateBasedPlayer(Player):
    """Throughput rule: estimate the speed as the harmonic mean of the last 5 measured download
    speeds and pick the highest quality that fits under it. (As in the Pensieve paper's 'RB'.)
    Harmonic mean = a cautious average: one very fast measurement can't pull it up much."""
    name = "rate-based"

    def __init__(self, window: int = 5):
        self.window = window

    def act(self, env) -> int:
        past = env.past_throughput[-self.window:]
        past = past[past > 0]
        if len(past) == 0:                               # first chunk: nothing measured yet
            return 0
        estimate_kbps = len(past) / np.sum(1.0 / past) * 1000
        fitting = [q for q, kbps in enumerate(config.BITRATES_KBPS) if kbps <= estimate_kbps]
        return max(fitting) if fitting else 0


class BufferBasedPlayer(Player):
    """BBA (Huang et al., SIGCOMM 2014): decide only from the buffer level.
      buffer < reservoir (5 s)            -> lowest quality (refill the buffer first)
      buffer >= reservoir + cushion (15 s) -> highest quality
      in between                          -> scale linearly from lowest to highest
    Same settings as the Pensieve paper's BB baseline."""
    name = "buffer-based"

    def __init__(self, reservoir: float = 5.0, cushion: float = 10.0):
        self.reservoir = reservoir
        self.cushion = cushion

    def act(self, env) -> int:
        b = env.buffer
        top = config.NUM_BITRATES - 1
        if b < self.reservoir:
            return 0
        if b >= self.reservoir + self.cushion:
            return top
        return int(top * (b - self.reservoir) / self.cushion)


class MPCPlayer(Player):
    """RobustMPC (Yin et al., SIGCOMM 2015), the strongest rule-based baseline in the Pensieve paper.
    A model-based controller: it plans with a model of the player instead of learning.

    Each chunk:
      1. predict the speed = harmonic mean of the last 5 measured speeds, divided by
         (1 + the largest prediction error of the last 5 chunks)   <- 'robust': be cautious after surprises
      2. try EVERY sequence of qualities for the next 5 chunks (6^5 = 7,776 sequences); for each, simulate
         download time, freezes and buffer with the predicted speed (+ RTT) and score it with the SAME QoE
         the RL agent is rewarded with (quality - mu x freeze - |change|)
      3. play the first quality of the best sequence, then re-plan next chunk.
    Standard settings from the paper; nothing is tuned. It never sees the real future speeds."""
    name = "MPC"

    def __init__(self, horizon: int = 5, window: int = 5, robust: bool = True):
        self.horizon, self.window, self.robust = horizon, window, robust
        self.mbps = np.array(config.BITRATES_KBPS) / 1000.0
        self._combos = {h: np.array(list(itertools.product(range(config.NUM_BITRATES), repeat=h)))
                        for h in range(1, horizon + 1)}
        self.reset()

    def reset(self):
        self.errors: list[float] = []
        self.last_prediction: float | None = None

    def predict_mbps(self, env) -> float | None:
        past = env.past_throughput[-self.window:]
        past = past[past > 0]
        if len(past) == 0:
            return None
        if self.last_prediction is not None:            # how wrong was last chunk's prediction?
            self.errors.append(abs(self.last_prediction - past[-1]) / past[-1])
        prediction = len(past) / np.sum(1.0 / past)
        self.last_prediction = prediction
        if self.robust and self.errors:
            prediction /= 1 + max(self.errors[-self.window:])
        return prediction

    def act(self, env) -> int:
        speed = self.predict_mbps(env)
        if speed is None:                               # first chunk: nothing measured yet
            return 0
        h = min(self.horizon, config.NUM_CHUNKS - env.chunk)
        plans = self._combos[h]                         # (sequences, h) quality indices
        buffer = np.full(len(plans), env.buffer)
        last = np.full(len(plans), env.last_quality)
        score = np.zeros(len(plans))
        for i in range(h):                              # simulate all sequences at once (vectorised)
            q = plans[:, i]
            download = env.video_sizes[q, env.chunk + i] * 8 / 1e6 / speed + env.rtt
            freeze = np.maximum(download - buffer, 0.0)
            buffer = np.minimum(np.maximum(buffer - download, 0.0) + config.CHUNK_SECONDS,
                                config.MAX_BUFFER_SECONDS)
            score += self.mbps[q] - env.mu * freeze - env.smooth_penalty * np.abs(self.mbps[q] - self.mbps[last])
            last = q
        return int(plans[np.argmax(score), 0])


def all_baselines() -> list[Player]:
    return [RandomPlayer(), RateBasedPlayer(), BufferBasedPlayer(), MPCPlayer()] + \
        [FixedPlayer(q) for q in range(config.NUM_BITRATES)]
