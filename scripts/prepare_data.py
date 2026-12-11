"""Build the data/ folder from a downloaded copy of the Pensieve-PPO repository.

Usage (from the project root):
    git clone --depth 1 https://github.com/godka/Pensieve-PPO.git ../Pensieve-PPO
    python scripts/prepare_data.py --source ../Pensieve-PPO/src

What it does:
  1. Copies the video chunk-size files (6 quality levels x 49 chunks).
  2. Drops traces whose average speed is below MIN_MEAN_MBPS (every quality would freeze).
  3. Splits the original training traces into train (80%) and val (20%) with a fixed seed.
  4. Keeps the original test traces as test (never used for training or tuning).
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.traces import read_trace_file  # noqa: E402


def copy_traces(files, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / f.name)


def keep_usable(files):
    kept, dropped = [], []
    for f in files:
        (kept if read_trace_file(f).mean_mbps >= config.MIN_MEAN_MBPS else dropped).append(f)
    return kept, dropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path,
                        help="path to Pensieve-PPO/src (contains train/, test/, envivio/)")
    args = parser.parse_args()
    src = args.source

    # Start fresh so re-running gives exactly the same result
    if config.TRACE_DIR.exists():
        shutil.rmtree(config.TRACE_DIR)

    # 1. Video sizes
    config.VIDEO_SIZE_DIR.mkdir(parents=True, exist_ok=True)
    for level in range(config.NUM_BITRATES):
        shutil.copy2(src / "envivio" / f"video_size_{level}", config.VIDEO_SIZE_DIR)

    # 2. Filter
    train_files, dropped_train = keep_usable(sorted((src / "train").iterdir()))
    test_files, dropped_test = keep_usable(sorted((src / "test").iterdir()))

    # 3. Train / val split (seeded so it is the same every time)
    rng = random.Random(config.SEED)
    rng.shuffle(train_files)
    n_val = round(len(train_files) * config.VAL_FRACTION)
    val_files, train_files = train_files[:n_val], train_files[n_val:]

    # 4. Copy
    copy_traces(train_files, config.TRACE_DIR / "train")
    copy_traces(val_files, config.TRACE_DIR / "val")
    copy_traces(test_files, config.TRACE_DIR / "test")

    print(f"train: {len(train_files)}  val: {len(val_files)}  test: {len(test_files)}")
    print(f"dropped (too slow): {len(dropped_train)} from train, {len(dropped_test)} from test")
    for f in dropped_train + dropped_test:
        print(f"   - {f.name}: {read_trace_file(f).mean_mbps:.2f} Mbps average")


if __name__ == "__main__":
    main()
