"""Phase 3: the ceiling. How much better than the rule-based players could ANY player possibly do?

Usage:  python scripts/evaluate_optimal.py        (validation; takes ~1-2 minutes)
Outputs: results/optimal_val_per_video.csv, results/headroom_val.csv, results/optimal_convergence.csv

Prints, per player: QoE per chunk, and the gap to the near-optimal player measured on the SAME
videos (paired), with a 95% confidence interval.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.evaluate import eval_episodes, evaluate_player  # noqa: E402
from abr.optimal import OptimalPlayer  # noqa: E402

BEAM = 3


def convergence_check(env, n_videos=10):
    """Does the answer still change if we search wider? Compare beam 1, 3, 9 on the first videos."""
    rows = []
    eps = eval_episodes(env)[:n_videos]
    sub = type(env)([env.traces[i] for i in sorted({i for i, _ in eps})], random_start=False)
    for beam in (1, 3, 9):
        df = evaluate_player(OptimalPlayer(beam=beam), env=sub)
        rows.append({"beam": beam, "qoe_per_chunk": df["qoe_per_chunk"].mean(), "videos": len(df)})
    return pd.DataFrame(rows)


def paired_gap(per_video, a, b):
    """Mean and 95% CI of (a - b) over the same videos."""
    x = per_video.pivot_table(index=["trace", "start_s"], columns="player", values="qoe_per_chunk")
    d = x[a] - x[b]
    return d.mean(), 1.96 * d.std() / np.sqrt(len(d))


def main(split: str = "val"):
    env = make_env(split)
    t = time.time()
    opt = evaluate_player(OptimalPlayer(beam=BEAM), env=env)
    print(f"near-optimal player: {len(opt)} videos in {time.time() - t:.0f} s")

    base = pd.read_csv(config.RESULTS_DIR / f"baselines_{split}_per_video.csv")
    per_video = pd.concat([base, opt], ignore_index=True)
    opt.to_csv(config.RESULTS_DIR / f"optimal_{split}_per_video.csv", index=False)

    rows = []
    for player in per_video["player"].unique():
        q = per_video.loc[per_video.player == player, "qoe_per_chunk"]
        gap, ci = paired_gap(per_video, opt["player"].iloc[0], player)
        rows.append({"player": player, "qoe_per_chunk": q.mean(), "qoe_ci95": 1.96 * q.std() / np.sqrt(len(q)),
                     "gap_to_optimal": gap, "gap_ci95": ci})
    table = pd.DataFrame(rows).sort_values("qoe_per_chunk", ascending=False).round(3)
    table.to_csv(config.RESULTS_DIR / f"headroom_{split}.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n" + table.to_string(index=False))

    conv = convergence_check(env)
    conv.to_csv(config.RESULTS_DIR / "optimal_convergence.csv", index=False)
    print("\nconvergence check (wider search should not change the answer):\n" + conv.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
