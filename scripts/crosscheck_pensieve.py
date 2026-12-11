"""Cross-check our simulator against the reference Pensieve simulator, chunk by chunk.

Runs the same traces, start points and quality choices through
  (a) our ABREnv (no noise) and
  (b) godka/Pensieve-PPO src/core.py Environment (its random noise switched off),
and reports the largest difference in download time, freeze time and buffer level.

Usage:
    git clone --depth 1 https://github.com/godka/Pensieve-PPO.git ../Pensieve-PPO
    python scripts/crosscheck_pensieve.py --pensieve ../Pensieve-PPO/src
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.env import ABREnv  # noqa: E402
from abr.traces import load_traces, load_video_sizes  # noqa: E402


def run_pensieve(core, trace, start_ptr, actions):
    env = core.Environment([list(trace.times)], [list(trace.mbps)], random_seed=0)
    env.cooked_time, env.cooked_bw = list(trace.times), list(trace.mbps)
    env.mahimahi_ptr, env.last_mahimahi_time = start_ptr, trace.times[start_ptr - 1]
    env.video_chunk_counter, env.buffer_size = 0, 0
    out = []
    for a in actions:
        delay_ms, sleep_ms, buffer_s, rebuf_s, *_ = env.get_video_chunk(a)
        out.append((delay_ms / 1000, rebuf_s, buffer_s))
    return np.array(out)


def run_ours(trace, start_ptr, actions, sizes):
    env = ABREnv([trace], video_sizes=sizes, random_start=False)
    env.reset(seed=0)
    env.seg, env.offset = start_ptr - 1, 0.0          # Pensieve pointer p == our segment p-1
    out = []
    for a in actions:
        _, _, _, _, info = env.step(a)
        out.append((info["download_s"], info["rebuffer_s"], info["buffer_s"]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pensieve", required=True, type=Path, help="path to Pensieve-PPO/src")
    args = ap.parse_args()

    sys.path.insert(0, str(args.pensieve))
    os.chdir(args.pensieve)                           # core.py reads ./envivio/video_size_*
    import core                                       # noqa: E402
    core.np.random.uniform = lambda low, high: 1.0    # switch off Pensieve's delay noise

    sizes = load_video_sizes()
    rng = np.random.default_rng(config.SEED)
    worst = np.zeros(3)
    runs = 0
    for split in ("train", "val", "test"):
        for trace in load_traces(split):
            starts = [1] + list(rng.integers(1, len(trace.times), size=2))
            policies = [[q] * config.NUM_CHUNKS for q in range(config.NUM_BITRATES)] + \
                       [list(rng.integers(0, config.NUM_BITRATES, size=config.NUM_CHUNKS))]
            for p in starts:
                for actions in policies:
                    a = run_pensieve(core, trace, int(p), actions)
                    b = run_ours(trace, int(p), actions, sizes)
                    worst = np.maximum(worst, np.abs(a - b).max(axis=0))
                    runs += 1
    print(f"compared {runs} videos x {config.NUM_CHUNKS} chunks")
    print(f"largest difference: download {worst[0]:.2e} s, freeze {worst[1]:.2e} s, buffer {worst[2]:.2e} s")
    ok = worst.max() < 1e-6
    print("MATCH" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
