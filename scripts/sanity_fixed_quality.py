"""Sanity check of the environment: stream every validation trace with a player that ALWAYS picks
the same quality, for each of the 6 qualities. Results must make sense before any RL:
  - higher fixed quality -> more freezing and a lower score
  - no single fixed quality is good everywhere: an adaptive player should beat all of them

Usage:  python scripts/sanity_fixed_quality.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.env import make_env  # noqa: E402


def main():
    env = make_env("val")
    print(f"{'always':>10} | {'QoE / video':>11} | {'freeze s / video':>16} | {'freezes / video':>15}")
    print("-" * 62)
    for q, kbps in enumerate(config.BITRATES_KBPS):
        qoe, freeze_s, freezes = [], [], []
        for i in range(len(env.traces)):
            env.reset(options={"trace_idx": i})
            total, fs, fc = 0.0, 0.0, 0
            for _ in range(config.NUM_CHUNKS):
                _, r, _, _, info = env.step(q)
                total += r
                fs += info["rebuffer_s"]
                fc += info["rebuffer_s"] > 0
            qoe.append(total), freeze_s.append(fs), freezes.append(fc)
        print(f"{kbps:>6} kbps | {np.mean(qoe):>11.1f} | {np.mean(freeze_s):>16.1f} | {np.mean(freezes):>15.1f}")


if __name__ == "__main__":
    main()
