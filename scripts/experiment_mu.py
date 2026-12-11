"""Experiment: how does the freeze penalty mu in the reward change what the DQN agent learns?

DQN is trained with mu = 1, 4.3 (the standard) and 10, same settings otherwise, 3 seeds each:
    python scripts/train_dqn.py --seed S --mu 1  --out dqn_mu1     (S = 0, 1, 2)
    python scripts/train_dqn.py --seed S --mu 10 --out dqn_mu10
    (mu = 4.3 is results/dqn_final/seed_*.zip)
Then each agent plays the test videos. Each row = mean over the seeds found; *_min / *_max = the
range across seeds (so a difference smaller than that range is not a real effect). Behaviour (quality, freezing) does not depend on mu, so the
three agents are compared on it directly; QoE is reported with the standard mu = 4.3 for all.

Usage:  python scripts/experiment_mu.py
Outputs: results/experiment_mu.csv, results/experiment_mu.png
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

RUNS = [(1.0, "dqn_mu1"), (4.3, "dqn_final"), (10.0, "dqn_mu10")]


def main():
    env = make_env("test")              # standard reward (mu = 4.3) for the QoE column
    per_seed = []
    for mu, folder in RUNS:
        for path in sorted((config.RESULTS_DIR / folder).glob("seed_*.zip")):
            player = DQNPlayer(DQN.load(path, device="cpu"))
            df = evaluate(lambda e, o: player.act_obs(o), f"mu={mu}", env=env)
            per_seed.append({"mu_in_training": mu, "seed": int(path.stem.split("_")[1]),
                             "avg_bitrate_kbps": df["avg_bitrate_kbps"].mean(),
                             "rebuffer_s_per_video": df["rebuffer_s"].mean(), "stalls_per_video": df["stalls"].mean(),
                             "switches_per_video": df["switches"].mean(),
                             "qoe_per_chunk_at_mu_4.3": df["qoe_per_chunk"].mean(), "videos": len(df)})
    seeds = pd.DataFrame(per_seed)
    seeds.round(3).to_csv(config.RESULTS_DIR / "experiment_mu_per_seed.csv", index=False)
    cols = ["avg_bitrate_kbps", "rebuffer_s_per_video", "stalls_per_video", "switches_per_video",
            "qoe_per_chunk_at_mu_4.3"]
    g = seeds.groupby("mu_in_training")
    table = g[cols].mean()
    for c in ("avg_bitrate_kbps", "rebuffer_s_per_video", "qoe_per_chunk_at_mu_4.3"):
        table[c + "_min"], table[c + "_max"] = g[c].min(), g[c].max()
    table.insert(0, "seeds", g.size())
    table = table.reset_index().round(3)
    table.to_csv(config.RESULTS_DIR / "experiment_mu.csv", index=False)
    pd.set_option("display.width", 200)
    print(seeds.round(3).to_string(index=False) + "\n\n" + table.to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    labels = [f"mu = {m:g}" for m in table["mu_in_training"]]
    shade = ["#85B7EB", "#185FA5", "#0C447C"]          # one hue, darker = bigger penalty
    x = np.arange(len(table))
    for ax, col, title, fmt in [(a1, "avg_bitrate_kbps", "average quality (kbps)", "{:.0f}"),
                                (a2, "rebuffer_s_per_video", "freeze time per video (s)", "{:.2f}")]:
        ax.bar(x, table[col], color=shade, width=0.6)
        for i, mu in enumerate(table["mu_in_training"]):
            v = seeds.loc[seeds.mu_in_training == mu, col]
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color="black", s=12, zorder=3)
            ax.text(i, max(v.max(), table[col].iloc[i]) * 1.07, fmt.format(table[col].iloc[i]),
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, labels)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([])
    counts = sorted(set(table["seeds"]))
    n = f"{counts[0]} seeds each" if len(counts) == 1 else ", ".join(str(k) for k in table["seeds"]) + " seeds"
    fig.suptitle(f"Raising the freeze penalty mu trades quality for fewer freezes (DQN, test videos)\n"
                 f"bars = mean over seeds ({n}), dots = each seed", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "experiment_mu.png", dpi=130)


if __name__ == "__main__":
    main()
