"""Checks for the demo timeline (wall-clock times of each chunk)."""
import pytest

from abr.demo_plot import timeline
from abr.evaluate import run_episode
from tests.test_env import constant_trace, simple_env


def test_timeline_by_hand():
    """Always 300 kbps at 1 Mbps (no RTT): every chunk takes 1.2 s, no waiting until the buffer is full,
    so chunk k ends at 1.2 * (k + 1) s."""
    env = simple_env(constant_trace(1.0))
    t = timeline(run_episode(env, lambda e, o: 0, 0))
    assert t["t_start"].iloc[0] == pytest.approx(0.0)
    assert t["t_end"].iloc[0] == pytest.approx(1.2)
    assert t["t_end"].iloc[4] == pytest.approx(6.0)
    assert (t["t_end"] >= t["t_start"]).all()


def test_buffer_path_by_hand():
    """Chunk 1: 1.2 s download from an empty buffer -> buffer 4 s at t=1.2.
    Chunk 2: 6 s download -> buffer drains 4 -> 0 by t=5.2, stays empty (frozen) until t=7.2, then +4 s."""
    import numpy as np
    import pandas as pd
    from abr.demo_plot import buffer_path
    chunks = pd.DataFrame([{"download_s": 1.2, "wait_s": 0.0, "buffer_s": 4.0},
                           {"download_s": 6.0, "wait_s": 0.0, "buffer_s": 4.0}])
    xs, ys = buffer_path(timeline(chunks), 100)
    pts = list(zip(np.round(xs, 6), np.round(ys, 6)))
    assert pts == [(0, 0), (1.2, 0), (1.2, 4), (5.2, 0), (7.2, 0), (7.2, 4)]
