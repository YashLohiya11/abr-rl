"""ABREnv: video streaming written as a reinforcement-learning environment (Gymnasium API).

One episode = streaming one video (49 chunks of 4 s) over one recorded internet-speed trace.
One step    = the agent picks a quality for the next chunk; the simulator downloads it.

MDP view (see notes/glossary.md):
    State  s : last quality, buffer level, last 8 download speeds and times, next chunk sizes, chunks left
    Action a : quality index 0..5  (300, 750, 1200, 1850, 2850, 4300 kbps)
    Reward r : QoE of the chunk = quality(Mbps) - mu * freeze_time(s) - |quality change|(Mbps)
    Episode  : ends after the last chunk (terminated = True)

Simulation rules (same rules as Pensieve's simulator, written from scratch and cross-checked
against godka/Pensieve-PPO src/core.py by scripts/crosscheck_pensieve.py):
  1. The chunk downloads at the trace's recorded speed (x 0.95 for packet headers). A trace sample
     (t_k, v_k) means "speed v_k during the interval that ENDS at t_k". The speed can change during
     the download; the trace loops back to the start if it runs out.
  2. One RTT (0.08 s) is added to the download time. During training, the download time can also be
     multiplied by random noise (0.9-1.1x) so the agent doesn't overfit exact trace values.
  3. While downloading, the buffer drains. If it hits 0, the video freezes (rebuffering) until the
     chunk arrives. The first chunk always freezes: that is the startup delay.
  4. The finished chunk adds 4 s to the buffer.
  5. If the buffer is above 60 s, the player waits in 0.5 s steps (time passes, buffer drains).
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from abr import config
from abr.traces import Trace, load_traces, load_video_sizes

OBS_SIZE = 1 + 1 + config.HISTORY_LEN + config.HISTORY_LEN + config.NUM_BITRATES + 1  # = 25
OBS_MAX = 10.0   # values are clipped to [0, 10]; normal values are about 0-2


class ABREnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        traces: list[Trace],
        video_sizes: np.ndarray | None = None,
        random_start: bool = True,
        rtt: float = config.RTT_SECONDS,
        payload_fraction: float = config.PAYLOAD_FRACTION,
        rebuffer_penalty: float = config.REBUFFER_PENALTY,
        smooth_penalty: float = config.SMOOTH_PENALTY,
        delay_noise: tuple[float, float] | None = None,
    ):
        """
        traces           : list of bandwidth traces to stream over
        video_sizes      : (6, 49) chunk sizes in bytes; loaded from data/ if None
        random_start     : True = start at a random point of the trace (training, more variety);
                           False = start at the beginning, or at options["start_s"] (evaluation)
        delay_noise      : e.g. (0.9, 1.1) to multiply each download time by random noise (training);
                           None = no noise (evaluation, repeatable)
        """
        super().__init__()
        if not traces:
            raise ValueError("need at least one trace")
        self.traces = traces
        self.video_sizes = load_video_sizes() if video_sizes is None else np.asarray(video_sizes)
        self.random_start = random_start
        self.rtt = rtt
        self.payload_fraction = payload_fraction
        self.mu = rebuffer_penalty
        self.smooth_penalty = smooth_penalty
        self.delay_noise = delay_noise
        self.bitrates_mbps = np.array(config.BITRATES_KBPS) / 1000.0

        self.action_space = spaces.Discrete(config.NUM_BITRATES)
        self.observation_space = spaces.Box(low=0.0, high=OBS_MAX, shape=(OBS_SIZE,), dtype=np.float32)

    # ------------------------------------------------------------------ episode start
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)          # sets self.np_random (seeded random generator)
        options = options or {}

        # choose which trace to stream over
        if "trace_idx" in options:
            self.trace_idx = int(options["trace_idx"])
        else:
            self.trace_idx = int(self.np_random.integers(len(self.traces)))
        trace = self.traces[self.trace_idx]
        # trace as segments: segment k runs from times[k] to times[k+1] at speed mbps[k+1]
        # (a sample describes the interval that ends at its timestamp - same as Pensieve)
        self.durations = np.diff(trace.times)
        self.speeds = trace.mbps[1:]

        # where in the trace we start
        self.seg, self.offset = 0, 0.0    # offset = seconds already used inside the current segment
        if self.random_start and "start_s" not in options:
            self.seg = int(self.np_random.integers(len(self.durations)))
        elif options.get("start_s", 0) > 0:
            self._move(seconds=float(options["start_s"]))

        self.chunk = 0                    # index of the next chunk to download
        self.buffer = 0.0                 # seconds of video waiting to be played
        self.last_quality = config.DEFAULT_QUALITY
        self.past_throughput = np.zeros(config.HISTORY_LEN)  # Mbit/s, oldest first
        self.past_download = np.zeros(config.HISTORY_LEN)    # seconds, oldest first
        return self._observation(), {"trace": trace.name}

    # ------------------------------------------------------------------ one decision
    def step(self, action):
        quality = int(action)
        if not self.action_space.contains(quality):
            raise ValueError(f"invalid action {action}")
        if self.chunk >= config.NUM_CHUNKS:
            raise RuntimeError("episode is over - call reset()")

        chunk_bits = float(self.video_sizes[quality, self.chunk]) * 8

        # rules 1-2: download over the trace, plus RTT (and optional noise)
        download_time = self._move(bits=chunk_bits) + self.rtt
        if self.delay_noise is not None:
            download_time *= float(self.np_random.uniform(*self.delay_noise))

        # rule 3: freeze if the buffer runs out before the chunk arrives
        rebuffer = max(download_time - self.buffer, 0.0)
        # rule 4: buffer drains during download, then the new chunk adds 4 s
        self.buffer = max(self.buffer - download_time, 0.0) + config.CHUNK_SECONDS
        # rule 5: wait (in 0.5 s steps) if the buffer is too full
        wait = 0.0
        if self.buffer > config.MAX_BUFFER_SECONDS:
            excess = self.buffer - config.MAX_BUFFER_SECONDS
            wait = math.ceil(excess / config.DRAIN_STEP_SECONDS - 1e-9) * config.DRAIN_STEP_SECONDS
            self._move(seconds=wait)
            self.buffer -= wait

        # reward = QoE of this chunk
        quality_mbps = self.bitrates_mbps[quality]
        change_mbps = abs(quality_mbps - self.bitrates_mbps[self.last_quality])
        reward = quality_mbps - self.mu * rebuffer - self.smooth_penalty * change_mbps

        # what the player measured (used in the next state)
        throughput = chunk_bits / download_time / 1e6
        self.past_throughput = np.append(self.past_throughput[1:], throughput)
        self.past_download = np.append(self.past_download[1:], download_time)

        self.last_quality = quality
        self.chunk += 1
        terminated = self.chunk == config.NUM_CHUNKS

        info = {
            "chunk": self.chunk - 1,
            "bitrate_kbps": config.BITRATES_KBPS[quality],
            "download_s": download_time,
            "rebuffer_s": rebuffer,
            "wait_s": wait,
            "buffer_s": self.buffer,
            "throughput_mbps": throughput,
            "reward_quality": quality_mbps,
            "reward_rebuffer": -self.mu * rebuffer,
            "reward_smooth": -self.smooth_penalty * change_mbps,
        }
        return self._observation(), float(reward), terminated, False, info

    # ------------------------------------------------------------------ helpers
    def _move(self, seconds: float | None = None, bits: float | None = None) -> float:
        """Move forward in the trace, either for a fixed number of seconds or until `bits`
        have been downloaded. Returns the time that passed."""
        elapsed = 0.0
        while True:
            time_left_in_seg = self.durations[self.seg] - self.offset
            if bits is not None:
                rate = self.speeds[self.seg] * 1e6 * self.payload_fraction   # bits per second
                if rate > 0 and rate * time_left_in_seg >= bits:
                    dt = bits / rate
                    self.offset += dt
                    return elapsed + dt
                bits -= rate * time_left_in_seg
            else:
                if time_left_in_seg >= seconds:
                    self.offset += seconds
                    return elapsed + seconds
                seconds -= time_left_in_seg
            elapsed += time_left_in_seg
            self.seg = (self.seg + 1) % len(self.durations)  # next segment (loop at the end)
            self.offset = 0.0

    def _observation(self) -> np.ndarray:
        if self.chunk < config.NUM_CHUNKS:
            next_sizes_mb = self.video_sizes[:, self.chunk] / 1e6
        else:
            next_sizes_mb = np.zeros(config.NUM_BITRATES)
        obs = np.concatenate([
            [self.bitrates_mbps[self.last_quality] / self.bitrates_mbps[-1]],   # last quality, 0-1
            [self.buffer / config.MAX_BUFFER_SECONDS],                          # buffer, 0-1
            self.past_throughput / 5.0,                                         # speeds, ~0-1
            self.past_download / 10.0,                                          # download times, ~0-1
            next_sizes_mb,                                                      # MB, ~0-2
            [(config.NUM_CHUNKS - self.chunk) / config.NUM_CHUNKS],             # chunks left, 0-1
        ])
        return np.clip(obs, 0.0, OBS_MAX).astype(np.float32)


def make_env(split: str = "train", **kwargs) -> ABREnv:
    """Convenience: an ABREnv over all traces of one split ('train', 'val' or 'test').
    Training: random start point + delay noise. Val/test: fixed starts, no noise (repeatable)."""
    if split == "train":
        kwargs.setdefault("delay_noise", config.DELAY_NOISE)
    else:
        kwargs.setdefault("random_start", False)
    return ABREnv(load_traces(split), **kwargs)
