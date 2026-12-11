"""Check that no test recording is a copy of a training/validation recording.

For every 150-second window of every test recording, search all train/val recordings of the same
dataset for a window with (a) the same shape (correlation > 0.95) AND (b) the same speed level
(mean within 5%, spread within 10%). A true copy matches on both; similar-looking traffic by chance
does not. As a control, the same search is repeated against time-reversed recordings.

Why this exists: the original Pensieve test set (142 processed Norway traces) turned out to contain
pieces of the same raw Norway logs that were in the training pool, and two logs recorded 4 minutes
apart on the same bus trip were near-copies. Both problems are fixed in scripts/prepare_data.py.

Usage:  python scripts/check_leakage.py      (exit code 0 = no leak found)
"""
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr.traces import load_traces  # noqa: E402

WINDOW_S = 150


def on_1s_grid(trace):
    t = trace.times - trace.times[0]
    return np.interp(np.arange(0, t[-1], 1.0), t, trace.mbps)


def count_copies(test, pool):
    hits, windows = 0, 0
    for x in test:
        for st in range(0, len(x) - WINDOW_S + 1, WINDOW_S):
            seg = x[st:st + WINDOW_S]
            z = (seg - seg.mean()) / (seg.std() + 1e-9)
            windows += 1
            for y in pool:
                if len(y) < WINDOW_S:
                    continue
                m = sliding_window_view(y, WINDOW_S)
                mu, sd = m.mean(1), m.std(1) + 1e-9
                corr = ((m - mu[:, None]) / sd[:, None]) @ z / WINDOW_S
                same = (corr > 0.95) & (np.abs(mu / seg.mean() - 1) < 0.05) & \
                       (np.abs(sd / (seg.std() + 1e-9) - 1) < 0.10)
                if same.any():
                    hits += 1
                    break
    return hits, windows


def main():
    test = load_traces("test")
    pool = load_traces("train") + load_traces("val")
    leaks = 0
    for ds in ("Norway", "FCC"):
        x = [on_1s_grid(t) for t in test if t.dataset == ds]
        p = [on_1s_grid(t) for t in pool if t.dataset == ds]
        real, n = count_copies(x, p)
        chance, _ = count_copies(x, [y[::-1].copy() for y in p])
        leaks += real
        print(f"{ds:6s}: {real}/{n} test windows have a copy in train/val (chance control: {chance}/{n})")
    print("NO LEAK FOUND" if leaks == 0 else "LEAK FOUND")
    sys.exit(0 if leaks == 0 else 1)


if __name__ == "__main__":
    main()
