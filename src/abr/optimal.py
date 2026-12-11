"""Near-optimal score for a video when the future internet speed is KNOWN (offline planning).

No real player can know the future, so this is a ceiling that every other method is measured against
("RL closes X% of the gap between rule-based and the ceiling"). Because the search below is cut down
(state merging + beam), it is a slightly LOW estimate of the true optimum: a method could in principle
score a little above it (none did: no player beat it on any val/test video). Reports call it
"near-optimal".

Method: dynamic programming with state merging (same idea as Pensieve's dp.cc).
  - A state after n chunks = (position in the trace, buffer level, last quality, reward so far).
  - From every state, try all 6 qualities for the next chunk, simulated EXACTLY with ABREnv's rules.
  - States that land in the same bucket (same last quality, and buffer and clock rounded to
    `resolution` seconds) are merged: only the one with the highest reward so far is kept.
  - After each chunk only the `beam` best states are kept FOR EACH (last quality, buffer level
    rounded to 1 s) group. Keeping every buffer level matters: a path that gave up some quality to
    build a big buffer has a lower reward so far but can win later. Trying all 6^48 paths is
    impossible; with a big enough beam the answer stops changing - scripts/evaluate_optimal.py checks
    this by comparing beam sizes, so the result is "near-optimal" (a slightly low estimate of the
    true optimum, never an impossible score: it is replayed in the real simulator).
  - The evaluation harness then plays the chosen path in the real ABREnv, so the reported score is
    one a player could actually achieve on that video.
"""
from __future__ import annotations

import math

import numpy as np

from abr import config
from abr.env import ABREnv


def _move(durs, speeds, seg, offset, payload, seconds=None, bits=None):
    """Same as ABREnv._move, as a pure function. Returns (elapsed, seg, offset)."""
    elapsed = 0.0
    n = len(durs)
    while True:
        left = durs[seg] - offset
        if bits is not None:
            rate = speeds[seg] * 1e6 * payload
            if rate > 0 and rate * left >= bits:
                dt = bits / rate
                return elapsed + dt, seg, offset + dt
            bits -= rate * left
        else:
            if left >= seconds:
                return elapsed + seconds, seg, offset + seconds
            seconds -= left
        elapsed += left
        seg = (seg + 1) % n
        offset = 0.0


def _prune(states: dict, beam: int) -> dict:
    """Keep the `beam` highest-reward states in each (last quality, whole-second buffer) group."""
    groups: dict = {}
    for key, st in states.items():
        groups.setdefault((st[4], int(st[3])), []).append((key, st))
    kept = {}
    for members in groups.values():
        if len(members) > beam:
            members.sort(key=lambda kv: kv[1][0], reverse=True)
            members = members[:beam]
        kept.update(members)
    return kept


def plan(env: ABREnv, resolution: float = 0.1, beam: int = 3) -> tuple[list[int], float]:
    """Best quality sequence for the video that `env` has just been reset to (it does not change env).
    Returns (actions, total reward of that path)."""
    durs, speeds = env.durations, env.speeds
    sizes_bits = env.video_sizes[:, :config.NUM_CHUNKS].astype(float) * 8
    br = env.bitrates_mbps
    payload, rtt, mu, sp = env.payload_fraction, env.rtt, env.mu, env.smooth_penalty
    seg_start = np.concatenate([[0.0], np.cumsum(durs)])   # clock time where each segment starts
    loop_len = seg_start[-1]

    # bucket key -> (reward, seg, offset, buffer, last_quality, laps of the trace, actions so far)
    states = {None: (0.0, env.seg, env.offset, env.buffer, env.last_quality, 0, ())}
    for chunk in range(env.chunk, config.NUM_CHUNKS):
        nxt = {}
        for reward, seg, offset, buffer, last_q, laps, actions in states.values():
            for q in range(config.NUM_BITRATES):
                dl, s2, o2 = _move(durs, speeds, seg, offset, payload, bits=sizes_bits[q, chunk])
                laps2 = laps + ((s2, o2) < (seg, offset))           # did the trace loop around?
                dl += rtt
                rebuf = max(dl - buffer, 0.0)
                b2 = max(buffer - dl, 0.0) + config.CHUNK_SECONDS
                if b2 > config.MAX_BUFFER_SECONDS:
                    wait = math.ceil((b2 - config.MAX_BUFFER_SECONDS) / config.DRAIN_STEP_SECONDS - 1e-9) \
                        * config.DRAIN_STEP_SECONDS
                    _, s3, o3 = _move(durs, speeds, s2, o2, payload, seconds=wait)
                    laps2 += (s3, o3) < (s2, o2)
                    s2, o2 = s3, o3
                    b2 -= wait
                r2 = reward + br[q] - mu * rebuf - sp * abs(br[q] - br[last_q])
                clock = laps2 * loop_len + seg_start[s2] + o2
                key = (q, round(b2 / resolution), round(clock / resolution))
                if key not in nxt or r2 > nxt[key][0]:
                    nxt[key] = (r2, s2, o2, b2, q, laps2, actions + (q,))
        states = _prune(nxt, beam)
    best = max(states.values(), key=lambda s: s[0])
    return list(best[6]), best[0]


class OptimalPlayer:
    """Plays the offline-optimal plan. It CHEATS by looking at the future trace, on purpose:
    it is only a measuring stick, never a real player."""

    def __init__(self, resolution: float = 0.1, beam: int = 3):
        self.resolution = resolution
        self.beam = beam
        self.name = "optimal (knows future)"
        self.actions: list[int] = []
        self.planned_value = None

    def reset(self):
        self.actions = []

    def act(self, env) -> int:
        if env.chunk == 0:                         # plan once, from the start of the video
            self.actions, self.planned_value = plan(env, self.resolution, self.beam)
        return self.actions[env.chunk]
