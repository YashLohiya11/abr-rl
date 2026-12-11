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
            assert t.duration >= config.MIN_DURATION_S


def test_every_split_has_both_datasets():
    for split in ("train", "val", "test"):
        assert {t.dataset for t in load_traces(split)} == {"FCC", "Norway"}


def test_sessions_never_cross_splits():
    """All logs of one route on one day must be in the same split (they are near-copies)."""
    import csv
    with open(config.DATA_DIR / "splits.csv") as fh:
        rows = list(csv.DictReader(fh))
    split_of = {}
    for r in rows:
        assert split_of.setdefault(r["session"], r["split"]) == r["split"], r["session"]


def test_splits_csv_matches_folders():
    import csv
    with open(config.DATA_DIR / "splits.csv") as fh:
        rows = list(csv.DictReader(fh))
    for split in ("train", "val", "test"):
        assert {r["file"] for r in rows if r["split"] == split} == {t.name for t in load_traces(split)}


def test_video_sizes_match_bitrate_ladder():
    sizes = load_video_sizes()
    assert sizes.shape[0] == config.NUM_BITRATES and sizes.shape[1] >= config.NUM_CHUNKS
    avg_kbps = sizes[:, :config.NUM_CHUNKS].mean(axis=1) * 8 / config.CHUNK_SECONDS / 1000
    # each level's real average should be within 5% of its nominal bitrate
    assert np.allclose(avg_kbps, config.BITRATES_KBPS, rtol=0.05)
