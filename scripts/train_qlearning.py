"""Phase 4: train tabular Q-learning with 3 seeds and compare it on validation.

Usage:  python scripts/train_qlearning.py              (about 3-5 minutes)
Outputs:
  results/qlearning/seed_<s>.npz           best Q-table per seed (chosen on validation)
  results/qlearning/history.csv            learning curves
  results/qlearning_learning_curve.png
  results/qlearning_val_per_video.csv
  results/comparison_val.csv               all methods so far, with paired gaps
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.evaluate import evaluate  # noqa: E402
from abr.qlearning import QLearningConfig, train  # noqa: E402

SEEDS = [0, 1, 2]
EPISODES = 50000
EVAL_EVERY = 2500


def main():
    out_dir = config.RESULTS_DIR / "qlearning"
    out_dir.mkdir(parents=True, exist_ok=True)
    val_env = make_env("val")

    def val_score(agent):
        return evaluate(lambda e, o: agent.act(e), "q", env=val_env)["qoe_per_chunk"].mean()

    histories, per_video = [], []
    for seed in SEEDS:
        print(f"seed {seed}:")
        cfg = QLearningConfig(episodes=EPISODES, eval_every=EVAL_EVERY, seed=seed)
        agent, hist = train(make_env("train"), cfg, val_score)
        agent.save(out_dir / f"seed_{seed}.npz")
        histories.append(pd.DataFrame(hist).assign(seed=seed))
        per_video.append(evaluate(lambda e, o: agent.act(e), f"q-learning (seed {seed})", env=val_env))

    history = pd.concat(histories, ignore_index=True)
    history.to_csv(out_dir / "history.csv", index=False)
    q_videos = pd.concat(per_video, ignore_index=True)
    q_videos.to_csv(config.RESULTS_DIR / "qlearning_val_per_video.csv", index=False)

    # learning curve: validation score during training, one line per seed
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for seed, h in history.groupby("seed"):
        ax.plot(h["episode"], h["val_qoe_per_chunk"], marker="o", ms=3, label=f"Q-learning seed {seed}")
    ref = pd.read_csv(config.RESULTS_DIR / "headroom_val.csv").set_index("player")["qoe_per_chunk"]
    for name, style in [("optimal (knows future)", "--"), ("rate-based", ":"), ("buffer-based", "-.")]:
        ax.axhline(ref[name], color="grey", linestyle=style, linewidth=1, label=name)
    ax.set(xlabel="training videos (episodes)", ylabel="validation QoE per chunk",
           title="Q-learning: validation score while training")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "qlearning_learning_curve.png", dpi=130)

    # comparison table with paired gaps (same videos for every method)
    base = pd.read_csv(config.RESULTS_DIR / "baselines_val_per_video.csv")
    opt = pd.read_csv(config.RESULTS_DIR / "optimal_val_per_video.csv")
    allv = pd.concat([base, opt, q_videos], ignore_index=True)
    wide = allv.pivot_table(index=["trace", "start_s"], columns="player", values="qoe_per_chunk")
    wide["q-learning (mean of 3 seeds)"] = wide[[c for c in wide.columns if c.startswith("q-learning")]].mean(axis=1)
    rows = []
    for col in ["optimal (knows future)", "q-learning (mean of 3 seeds)"] + \
               [c for c in wide.columns if c.startswith("q-learning (seed")] + \
               ["rate-based", "buffer-based", "always-300"]:
        d_rb = wide[col] - wide["rate-based"]
        d_opt = wide["optimal (knows future)"] - wide[col]
        n = len(wide)
        rows.append({"player": col, "qoe_per_chunk": wide[col].mean(),
                     "vs_rate_based": d_rb.mean(), "vs_rate_based_ci95": 1.96 * d_rb.std() / np.sqrt(n),
                     "gap_to_optimal": d_opt.mean()})
    table = pd.DataFrame(rows).round(3)
    rb_gap = table.loc[table.player == "rate-based", "gap_to_optimal"].item()
    table["share_of_gap_closed"] = ((rb_gap - table["gap_to_optimal"]) / rb_gap).round(2)
    table.to_csv(config.RESULTS_DIR / "comparison_val.csv", index=False)
    pd.set_option("display.width", 160)
    print("\nValidation, 58 videos (paired comparisons on the same videos):\n" + table.to_string(index=False))


if __name__ == "__main__":
    main()
