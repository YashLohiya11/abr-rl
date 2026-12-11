"""Build the data/ folder from a downloaded copy of the Pensieve-PPO repository.

Usage (from the project root):
    git clone --depth 1 https://github.com/godka/Pensieve-PPO.git ../Pensieve-PPO
    python scripts/prepare_data.py --source ../Pensieve-PPO/src

What it does:
  1. Copies the video chunk-size files (6 quality levels).
  2. Uses ONLY the repository's train/ folder: 59 FCC broadband traces + 68 raw Norway 3G logs.
     Its test/ folder (142 processed Norway traces) is NOT used: we found that several of those
     test traces are cut from the same recordings as the raw Norway logs (correlation ~0.98-0.99 over
     the whole trace), so using them as a test set would leak training data into the test.
  3. Drops recordings that are too slow (average < MIN_MEAN_MBPS) or too short (< MIN_DURATION_S).
  4. Splits BY SESSION into train / val / test. A session is one FCC recording, or all Norway logs of
     the same route on the same day (two logs started minutes apart on the same bus trip are
     near-copies, so they must stay together). Every session goes to exactly one split. The split is
     stratified by dataset (FCC / Norway) and transport type (bus, tram, ...) so all three splits
     have the same mix. Seeded, so it is identical every time.
  5. Writes data/splits.csv listing every recording, its split and its statistics.
"""
import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.traces import read_trace_file  # noqa: E402


def session_of(name: str) -> str:
    """Recordings that must stay in the same split: Norway logs of one route on one day."""
    return name if name.startswith("trace_") else name.split("_")[0]   # 'bus.<route>-report.<date>'


def group_of(name: str) -> str:
    """Stratification group: FCC, or Norway + transport type (bus, car, ferry, metro, train, tram)."""
    return "FCC" if name.startswith("trace_") else "Norway-" + name.split(".")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path,
                        help="path to Pensieve-PPO/src (contains train/ and envivio/)")
    args = parser.parse_args()
    src = args.source

    if config.TRACE_DIR.exists():                       # start fresh: same result every run
        shutil.rmtree(config.TRACE_DIR)

    # 1. video sizes
    config.VIDEO_SIZE_DIR.mkdir(parents=True, exist_ok=True)
    for level in range(config.NUM_BITRATES):
        shutil.copy2(src / "envivio" / f"video_size_{level}", config.VIDEO_SIZE_DIR)

    # 2-3. load and filter recordings
    groups, dropped = defaultdict(list), []
    for f in sorted((src / "train").iterdir()):
        t = read_trace_file(f)
        if t.mean_mbps < config.MIN_MEAN_MBPS:
            dropped.append((f.name, f"too slow ({t.mean_mbps:.2f} Mbps)"))
        elif t.duration < config.MIN_DURATION_S:
            dropped.append((f.name, f"too short ({t.duration:.0f} s)"))
        else:
            groups[group_of(f.name)].append((f, t))

    # 4. stratified split by session
    rng = random.Random(config.SEED)
    rows = []
    for group in sorted(groups):
        sessions = defaultdict(list)
        for f, t in groups[group]:
            sessions[session_of(f.name)].append((f, t))
        keys = sorted(sessions)
        rng.shuffle(keys)
        n = len(keys)
        n_test = max(1, round(n * config.TEST_FRACTION)) if n >= 3 else 0
        n_val = max(1, round(n * config.VAL_FRACTION)) if n >= 4 else 0
        for i, key in enumerate(keys):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            dest = config.TRACE_DIR / split
            dest.mkdir(parents=True, exist_ok=True)
            for f, t in sessions[key]:
                shutil.copy2(f, dest / f.name)
                rows.append({"file": f.name, "split": split, "group": group, "session": key,
                             "dataset": "FCC" if group == "FCC" else "Norway",
                             "duration_s": round(t.duration), "mean_mbps": round(t.mean_mbps, 3)})

    # 5. record the split
    rows.sort(key=lambda r: (r["split"], r["group"], r["file"]))
    with open(config.DATA_DIR / "splits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        fcc = sum(r["dataset"] == "FCC" for r in part)
        print(f"{split:5s}: {len(part):3d} recordings ({fcc} FCC, {len(part) - fcc} Norway)")
    print(f"dropped {len(dropped)}:")
    for name, why in dropped:
        print(f"   - {name}: {why}")


if __name__ == "__main__":
    main()
