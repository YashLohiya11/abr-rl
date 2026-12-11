"""Sanity checks on the data. Run with:  python -m pytest -q"""
import numpy as np

from abr import config
from abr.traces import load_traces, load_video_sizes


def test_splits_are_not_empty_and_do_not_overlap():
    names = {s: {t.name for t in load_traces(s)} for s in ("train", "val", "test")}
    assert all(len(n) > 0 for n in names.values())
    assert not names["train"] & names["val"]
    assert not names["train"] & names["test"]
    assert not names["val"] & names["test"]


def test_traces_are_valid():
    for split in ("train", "val", "test"):
        for t in load_traces(split):
            assert np.all(np.diff(t.times) > 0), f"{t.name}: time must keep increasing"
            assert np.all(t.mbps >= 0), f"{t.name}: speed can't be negative"
            assert t.mean_mbps >= config.MIN_MEAN_MBPS


def test_video_sizes_match_bitrate_ladder():
    sizes = load_video_sizes()
    assert sizes.shape == (config.NUM_BITRATES, config.NUM_CHUNKS)
    avg_kbps = sizes.mean(axis=1) * 8 / config.CHUNK_SECONDS / 1000
    # each level's real average should be within 5% of its nominal bitrate
    assert np.allclose(avg_kbps, config.BITRATES_KBPS, rtol=0.05)
