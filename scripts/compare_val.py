"""Compare every method on the validation videos (paired: the same 58 videos for all).

Usage:  python scripts/compare_val.py [dqn folder under results/, default dqn_final]
Needs:  baselines (evaluate_baselines.py), optimal (evaluate_optimal.py),
        Q-learning (train_qlearning.py), DQN (train_dqn.py --seed 0/1/2)
Outputs: results/comparison_val.csv, results/dqn_val_per_video.csv, results/learning_curves.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.dqn import DQNPlayer  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.evaluate import evaluate  # noqa: E402

R = config.RESULTS_DIR


DQN_DIR = R / (sys.argv[1] if len(sys.argv) > 1 else "dqn_final")   # results/dqn = first 500k-step runs


def dqn_per_video(env):
    rows = []
    for path in sorted(DQN_DIR.glob("seed_*.zip")):
        seed = path.stem.split("_")[1]
        player = DQNPlayer(DQN.load(path, device="cpu"))
        rows.append(evaluate(lambda e, o: player.act_obs(o), f"dqn (seed {seed})", env=env))
    return pd.concat(rows, ignore_index=True)


def main():
    env = make_env("val")
    dqn = dqn_per_video(env)
    dqn.to_csv(R / "dqn_val_per_video.csv", index=False)
    allv = pd.concat([pd.read_csv(R / f) for f in ["baselines_val_per_video.csv", "optimal_val_per_video.csv",
                                                   "qlearning_val_per_video.csv"]] + [dqn], ignore_index=True)
    wide = allv.pivot_table(index=["trace", "start_s"], columns="player", values="qoe_per_chunk")
    for algo in ("q-learning", "dqn"):
        wide[f"{algo} (mean of seeds)"] = wide[[c for c in wide.columns if c.startswith(f"{algo} (seed")]].mean(axis=1)

    order = ["optimal (knows future)", "dqn (mean of seeds)"] + sorted(c for c in wide if c.startswith("dqn (seed")) + \
            ["q-learning (mean of seeds)"] + sorted(c for c in wide if c.startswith("q-learning (seed")) + \
            ["MPC", "rate-based", "buffer-based", "always-300"]
    n = len(wide)
    rb_gap = (wide["optimal (knows future)"] - wide["rate-based"]).mean()
    rows = []
    for col in order:
        d = wide[col] - wide["rate-based"]
        gap = (wide["optimal (knows future)"] - wide[col]).mean()
        rows.append({"player": col, "qoe_per_chunk": wide[col].mean(),
                     "vs_rate_based": d.mean(), "vs_rate_based_ci95": 1.96 * d.std() / np.sqrt(n),
                     "wins_vs_rate_based": f"{int((d > 1e-9).sum())}/{n}",
                     "gap_to_optimal": gap, "share_of_gap_closed": (rb_gap - gap) / rb_gap})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(R / "comparison_val.csv", index=False)
    pd.set_option("display.width", 180)
    print(f"Validation, {n} videos (paired, same videos for every method):\n" + table.to_string(index=False))

    # learning curves of both RL agents (validation score during training)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    q_hist = pd.read_csv(R / "qlearning" / "history.csv")
    for seed, h in q_hist.groupby("seed"):
        axes[0].plot(h["episode"], h["val_qoe_per_chunk"], marker="o", ms=3, label=f"seed {seed}")
    for path in sorted(DQN_DIR.glob("history_seed_*.csv")):
        h = pd.read_csv(path)
        axes[1].plot(h["episodes"], h["val_qoe_per_chunk"], marker="o", ms=3, label=f"seed {h['seed'].iloc[0]}")
    ref = table.set_index("player")["qoe_per_chunk"]
    for ax, title in zip(axes, ["Q-learning (table, 486 states)", "DQN (neural network, 25 inputs)"]):
        for name, style, color in [("optimal (knows future)", "--", "grey"), ("MPC", "-", "#D85A30"),
                                   ("rate-based", ":", "grey"), ("buffer-based", "-.", "grey")]:
            label = {"optimal (knows future)": "near-optimal (knows future)", "MPC": "RobustMPC"}.get(name, name)
            ax.axhline(ref[name], color=color, linestyle=style, linewidth=1, label=label)
        ax.set(title=title, xlabel="training videos (episodes)")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("validation QoE per chunk (58 videos)")
    fig.suptitle("Validation score during training; each seed keeps its best checkpoint (= early stopping on val)",
                 fontsize=10)
    axes[0].set_ylim(bottom=max(-1.5, axes[0].get_ylim()[0]))
    fig.tight_layout()
    fig.savefig(R / "learning_curves.png", dpi=130)
    print("saved", R / "learning_curves.png")


if __name__ == "__main__":
    main()
