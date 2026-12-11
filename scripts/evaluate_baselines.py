"""Phase 2: score every rule-based player on the validation recordings.

Usage:  python scripts/evaluate_baselines.py
Outputs: results/baselines_val_per_video.csv, results/baselines_val_summary.csv

The test split is NOT used here; every method is scored on test once, at the end (Phase 6).
Units: QoE per chunk (average over the 48 chunks of a video, as in the Pensieve paper);
rebuffer/stalls are freezes AFTER the video started; startup_s is the wait before the first frame.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.evaluate import eval_episodes, evaluate_player, summary_table  # noqa: E402
from abr.players import all_baselines  # noqa: E402


def main(split: str = "val"):
    env = make_env(split)
    per_video = pd.concat([evaluate_player(p, env=env) for p in all_baselines()], ignore_index=True)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    per_video.to_csv(config.RESULTS_DIR / f"baselines_{split}_per_video.csv", index=False)
    table = summary_table(per_video)
    table.to_csv(config.RESULTS_DIR / f"baselines_{split}_summary.csv")

    pd.set_option("display.width", 160)
    print(f"Rule-based players on {split}: {len(env.traces)} recordings, {len(eval_episodes(env))} videos\n")
    print(table.to_string())
    print("\nBy dataset (top 3 players):")
    by_ds = summary_table(per_video, by_dataset=True)
    top = table.index[:3]
    print(by_ds[by_ds.index.get_level_values(0).isin(top)].to_string())


if __name__ == "__main__":
    main()
