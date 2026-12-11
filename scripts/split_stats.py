"""How hard is each split? Explains why validation scores are much lower than test scores.

For every split, look at the internet speed during the evaluation videos (one 192 s window every 300 s
of each recording, the same windows the methods are scored on) and report:
  recordings, videos, how many come from FCC (US broadband) vs Norway (3G),
  mean speed, the share of time below 0.3 Mbps (slower than the lowest quality = freezes are likely),
  and how jumpy the speed is (coefficient of variation = std / mean within a window).

Usage:  python scripts/split_stats.py       Output: results/split_stats.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.env import ABREnv  # noqa: E402
from abr.evaluate import eval_episodes  # noqa: E402
from abr.traces import load_traces  # noqa: E402

VIDEO_S = config.NUM_CHUNKS * config.CHUNK_SECONDS


def window_stats(trace, start: float) -> tuple[float, float, float]:
    """Time-weighted mean speed, share of time < 0.3 Mbps, and CV inside [start, start + 192 s].
    Sample k of a trace = the speed during the interval that ENDS at times[k] (as in the simulator)."""
    t0, t1 = trace.times[:-1], trace.times[1:]
    lo, hi = np.maximum(t0, start), np.minimum(t1, start + VIDEO_S)
    w = np.clip(hi - lo, 0, None)
    v = trace.mbps[1:]
    mean = np.sum(w * v) / np.sum(w)
    slow = np.sum(w * (v < 0.3)) / np.sum(w)
    cv = np.sqrt(np.sum(w * (v - mean) ** 2) / np.sum(w)) / mean if mean > 0 else np.nan
    return mean, slow, cv


def main():
    rows = []
    for split in ("train", "val", "test"):
        traces = load_traces(split)
        env = ABREnv(traces, random_start=False)
        eps = eval_episodes(env)
        stats = np.array([window_stats(traces[i], s) for i, s in eps])
        fcc = sum(traces[i].dataset == "FCC" for i, _ in eps)
        rows.append({"split": split, "recordings": len(traces), "videos": len(eps),
                     "fcc_videos": fcc, "norway_videos": len(eps) - fcc,
                     "mean_speed_mbps": stats[:, 0].mean(), "median_speed_mbps": np.median(stats[:, 0]),
                     "share_time_below_0.3mbps": stats[:, 1].mean(), "speed_cv": np.nanmean(stats[:, 2])})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(config.RESULTS_DIR / "split_stats.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
