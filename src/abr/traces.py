"""Loading bandwidth traces and video chunk sizes from the data folder."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from abr import config


@dataclass
class Trace:
    """One recording of internet speed over time."""
    name: str
    times: np.ndarray   # seconds from the start of the recording
    mbps: np.ndarray    # measured download speed at that time, in Mbit/s

    @property
    def dataset(self) -> str:
        """'FCC' (US broadband) or 'Norway' (3G on buses, trams, ferries, ...)."""
        return "FCC" if self.name.startswith("trace_") else "Norway"

    @property
    def mean_mbps(self) -> float:
        return float(self.mbps.mean())

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0])


def read_trace_file(path: Path) -> Trace:
    """Each line in a trace file is: <time in seconds> <speed in Mbit/s>."""
    data = np.loadtxt(path, ndmin=2)
    return Trace(name=path.name, times=data[:, 0], mbps=data[:, 1])


def load_traces(split: str) -> list[Trace]:
    """Load every trace in data/traces/<split>/ (split is 'train', 'val' or 'test'), sorted by name."""
    folder = config.TRACE_DIR / split
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found - run scripts/prepare_data.py first")
    return [read_trace_file(p) for p in sorted(folder.iterdir()) if p.is_file()]


def load_video_sizes() -> np.ndarray:
    """Return an array of shape (NUM_BITRATES, NUM_CHUNKS): size in bytes of every chunk at every quality."""
    sizes = []
    for level in range(config.NUM_BITRATES):
        path = config.VIDEO_SIZE_DIR / f"video_size_{level}"
        sizes.append(np.loadtxt(path, dtype=np.int64))
    return np.array(sizes)
