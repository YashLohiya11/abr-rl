"""Look at the data before using it: prints summary numbers and saves results/data_overview.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.traces import load_traces, load_video_sizes  # noqa: E402


def main():
    splits = {s: load_traces(s) for s in ("train", "val", "test")}
    for s, traces in splits.items():
        means = np.array([t.mean_mbps for t in traces])
        print(f"{s:5s}: {len(traces):3d} traces | average speed min {means.min():.2f}, "
              f"median {np.median(means):.2f}, max {means.max():.2f} Mbps")

    sizes = load_video_sizes()
    avg_kbps = sizes.mean(axis=1) * 8 / config.CHUNK_SECONDS / 1000
    print("video sizes:", sizes.shape, "-> average kbps per level:", np.round(avg_kbps).astype(int).tolist())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    rng = np.random.default_rng(config.SEED)
    for t in rng.choice(splits["train"], size=4, replace=False):
        axes[0].plot(t.times, t.mbps, linewidth=0.8, label=t.name[:28])
    for kbps in config.BITRATES_KBPS:
        axes[0].axhline(kbps / 1000, color="grey", linestyle=":", linewidth=0.7)
    axes[0].set(xlim=(0, 300), xlabel="time (s)", ylabel="speed (Mbit/s)",
                title="4 training traces (dotted lines = the 6 quality levels)")
    axes[0].legend(fontsize=7)

    for s, traces in splits.items():
        axes[1].hist([t.mean_mbps for t in traces], bins=25, alpha=0.6, label=s)
    axes[1].set(xlabel="average speed of a trace (Mbit/s)", ylabel="number of traces",
                title="How fast is the internet in each split?")
    axes[1].legend()
    fig.tight_layout()
    out = config.RESULTS_DIR / "data_overview.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
