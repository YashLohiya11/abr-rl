"""Phase 6: the FINAL evaluation on the held-out test recordings. Run once, after all settings are locked.

Every method plays the same test videos (one every 300 s of each of the 22 test recordings):
rule-based players, RobustMPC (model-based, plans with the same QoE), the near-optimal ceiling,
Q-learning (3 seeds) and DQN (3 seeds). 'DQN' / 'Q-learning' rows = the mean of their 3 seeds on each video.

Usage:  python scripts/evaluate_test.py --dqn-dir dqn_final
        python scripts/evaluate_test.py --from-csv   (tables/plots again; plays only rule-based players
                                                    missing from the CSV, e.g. MPC added after the first run)
Outputs (results/test/):
  per_video.csv      one row per method per video
  summary.csv        averages with 95% confidence intervals
  paired.csv         RL vs each rule on the SAME videos (and per recording): mean difference, 95% CI,
                     wins, Wilcoxon signed-rank p-value
  by_dataset.csv     the summary split into FCC (US broadband) and Norway (3G)
  qoe_bar.png, paired_diff.png, qoe_cdf.png, qoe_parts.png, tradeoff.png
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.dqn import DQNPlayer  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.evaluate import eval_episodes, evaluate, evaluate_player  # noqa: E402
from abr.optimal import OptimalPlayer  # noqa: E402
from abr.players import BufferBasedPlayer, FixedPlayer, MPCPlayer, RandomPlayer, RateBasedPlayer  # noqa: E402
from abr.qlearning import QLearningAgent  # noqa: E402

MAIN = ["optimal (knows future)", "MPC", "DQN", "Q-learning", "rate-based", "buffer-based", "always-300", "random"]
# what the plots call each method (the CSVs keep the short keys)
LABEL = {"optimal (knows future)": "near-optimal (knows future)", "DQN": "DQN (RL, mean of 3 seeds)",
         "Q-learning": "Q-learning (RL, mean of 3 seeds)", "MPC": "RobustMPC (plans, no learning)"}
# one style per method, the same in every plot: DQN is the one accent, the rest are quiet
STYLE = {"optimal (knows future)": dict(color="#888780", ls="--"), "DQN": dict(color="#185FA5", ls="-", lw=2.4),
         "Q-learning": dict(color="#7F77DD", ls="-"), "MPC": dict(color="#D85A30", ls="-", lw=1.8), "rate-based": dict(color="#2C2C2A", ls="-"),
         "buffer-based": dict(color="#888780", ls="-."), "always-300": dict(color="#B4B2A9", ls=":"),
         "random": dict(color="#D3D1C7", ls=":")}


def ci95(x):
    x = np.asarray(x, dtype=float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def rule_players():
    return [RandomPlayer(), RateBasedPlayer(), BufferBasedPlayer(), MPCPlayer()] + [FixedPlayer(q) for q in range(6)]


def lab(m: str) -> str:
    return LABEL.get(m, m)


def run_all(env, dqn_dir: Path) -> pd.DataFrame:
    parts = []
    for p in rule_players():
        parts.append(evaluate_player(p, env=env))
    t = time.time()
    parts.append(evaluate_player(OptimalPlayer(beam=3), env=env))
    print(f"  ceiling done in {time.time() - t:.0f} s", flush=True)
    for path in sorted((config.RESULTS_DIR / "qlearning").glob("seed_*.npz")):
        agent = QLearningAgent.load(path)
        parts.append(evaluate(lambda e, o: agent.act(e), f"Q-learning (seed {path.stem[5:]})", env=env))
    for path in sorted(dqn_dir.glob("seed_*.zip")):
        player = DQNPlayer(DQN.load(path, device="cpu"))
        parts.append(evaluate(lambda e, o: player.act_obs(o), f"DQN (seed {path.stem[5:]})", env=env))
    return pd.concat(parts, ignore_index=True)


def add_seed_means(per_video: pd.DataFrame) -> pd.DataFrame:
    """Add 'DQN' and 'Q-learning' rows = average of their seeds on each video."""
    rows = [per_video]
    num = per_video.select_dtypes("number").columns.drop("start_s")
    for algo in ("DQN", "Q-learning"):
        sub = per_video[per_video.player.str.startswith(f"{algo} (seed")]
        mean = sub.groupby(["trace", "dataset", "start_s"], as_index=False)[list(num)].mean()
        rows.append(mean.assign(player=algo))
    return pd.concat(rows, ignore_index=True)


def summary(per_video: pd.DataFrame, keys=("player",)) -> pd.DataFrame:
    g = per_video.groupby(list(keys))
    t = g.agg(videos=("qoe_per_chunk", "size"), qoe_per_chunk=("qoe_per_chunk", "mean"),
              avg_bitrate_kbps=("avg_bitrate_kbps", "mean"), rebuffer_s=("rebuffer_s", "mean"),
              stalls=("stalls", "mean"), switches=("switches", "mean"), startup_s=("startup_s", "mean"),
              part_quality=("part_quality", "mean"), part_rebuffer=("part_rebuffer", "mean"),
              part_smooth=("part_smooth", "mean"))
    t.insert(2, "qoe_ci95", g["qoe_per_chunk"].apply(ci95))
    return t.sort_values("qoe_per_chunk", ascending=False).round(3)


def paired(per_video: pd.DataFrame, unit: str = "video") -> pd.DataFrame:
    """unit='video': each test video is one pair. unit='recording': videos of the same recording are
    averaged first (they share one network, so they are not independent) - the stricter test."""
    wide = per_video.pivot_table(index=["trace", "start_s"], columns="player", values="qoe_per_chunk")
    if unit == "recording":
        wide = wide.groupby(level="trace").mean()
    opt = wide["optimal (knows future)"]
    rows = []
    for a in ["DQN", "DQN (seed 0)", "DQN (seed 1)", "DQN (seed 2)", "Q-learning"]:
        for b in ["rate-based", "buffer-based", "MPC", "Q-learning"]:
            if a == b or a not in wide or b not in wide:
                continue
            d = wide[a] - wide[b]
            p = wilcoxon(wide[a], wide[b]).pvalue if (d != 0).any() else 1.0
            gap_b = (opt - wide[b]).mean()
            rows.append({"unit": unit, "method": a, "vs": b, "pairs": len(d), "mean_diff": round(d.mean(), 4),
                         "ci95": round(ci95(d), 4), "wins": int((d > 1e-9).sum()), "losses": int((d < -1e-9).sum()),
                         "wilcoxon_p": float(f"{p:.3g}"), "share_of_gap_closed": round(d.mean() / gap_b, 4)})
    return pd.DataFrame(rows)


def plots(per_video: pd.DataFrame, table: pd.DataFrame, out: Path):
    t = table.loc[[m for m in MAIN if m in table.index]]
    tb = t.drop(index=["random"], errors="ignore").sort_values("qoe_per_chunk")
    bar_colors = ["#185FA5" if m == "DQN" else "#D85A30" if m == "MPC" else "#B4B2A9" for m in tb.index]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.barh([lab(m) for m in tb.index], tb["qoe_per_chunk"], xerr=tb["qoe_ci95"], color=bar_colors, capsize=3)
    for y, (m, v) in enumerate(tb["qoe_per_chunk"].items()):
        ax.text(v + tb["qoe_ci95"].max() + 0.03, y, f"{v:.2f}", va="center", fontsize=9)
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set(xlabel="QoE per chunk (higher is better); bars = mean over 84 test videos, whiskers = 95% CI",
           title="Final test: DQN beats the simple rules; RobustMPC is slightly ahead")
    ax.text(0.99, 0.10, "whiskers overlap, but the paired test (next figure) compares\nmethods on the SAME videos",
            transform=ax.transAxes, ha="right", fontsize=7.5, color="#5F5E5A")
    if "random" in t.index:
        ax.text(0.99, 0.02, f"random: {t.loc['random', 'qoe_per_chunk']:.1f} (off scale, not shown)",
                transform=ax.transAxes, ha="right", fontsize=8, color="#5F5E5A")
    ax.set_xlim(0, tb["qoe_per_chunk"].max() + tb["qoe_ci95"].max() + 0.25)
    fig.tight_layout(); fig.savefig(out / "qoe_bar.png", dpi=130); plt.close(fig)

    # paired view: DQN minus each rule, per recording (the stricter unit), with 95% CI
    wide = per_video.pivot_table(index=["trace", "start_s"], columns="player", values="qoe_per_chunk")
    rec = wide.groupby(level="trace").mean()
    comps = ["rate-based", "buffer-based", "Q-learning", "MPC"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for y, b in enumerate(comps):
        d = rec["DQN"] - rec[b]
        ax.scatter(d, np.full(len(d), y) + np.linspace(-0.15, 0.15, len(d)), s=14, color="#B4B2A9", zorder=2)
        ax.errorbar(d.mean(), y, xerr=ci95(d), fmt="o", color="#185FA5", capsize=4, ms=7, zorder=3)
        ax.text(d.mean(), y - 0.33, f"{d.mean():+.2f}  (DQN better on {int((d > 0).sum())}/{len(d)} recordings)",
                ha="center", fontsize=8.5, color="#185FA5")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(range(len(comps)), [f"DQN minus {lab(b).split(' (')[0]}" for b in comps])
    ax.set_ylim(len(comps) - 0.55, -0.8)
    ax.set(xlabel="difference in QoE per chunk, one grey dot per test recording (right of 0 = DQN better)",
           title="Final test, paired per recording: DQN beats the rules, slightly behind RobustMPC")
    fig.tight_layout(); fig.savefig(out / "paired_diff.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in ["optimal (knows future)", "MPC", "DQN", "rate-based", "buffer-based", "Q-learning"]:
        x = np.sort(per_video.loc[per_video.player == m, "qoe_per_chunk"].values)
        st = STYLE[m]
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=lab(m), color=st["color"], ls=st["ls"], lw=st.get("lw", 1.4))
    ax.set(xlabel="QoE per chunk of one video", ylabel="fraction of test videos", xlim=(-2, 2.5),
           title="Final test: distribution over videos (further right = better)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "qoe_cdf.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.2))
    names = [m for m in MAIN[:7] if m in t.index]
    y = np.arange(len(names))
    ax.barh(y, t.loc[names, "part_quality"], color="#1D9E75", label="+ video quality (Mbps)")
    ax.barh(y, t.loc[names, "part_rebuffer"], color="#E24B4A", label="- freeze penalty (4.3 x seconds)")
    ax.barh(y, t.loc[names, "part_smooth"], left=t.loc[names, "part_rebuffer"], color="#EF9F27",
            label="- quality-change penalty")
    ax.scatter(t.loc[names, "qoe_per_chunk"], y, color="black", zorder=3, label="= QoE per chunk")
    ax.set_yticks(y, [lab(m) for m in names]); ax.invert_yaxis(); ax.axvline(0, color="black", linewidth=0.6)
    ax.set(xlabel="per chunk", title="Final test: where each method's QoE comes from")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(out / "qoe_parts.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in MAIN:
        if m in t.index:
            ax.scatter(t.loc[m, "rebuffer_s"], t.loc[m, "avg_bitrate_kbps"], s=70 if m == "DQN" else 45,
                       color=STYLE[m]["color"])
            ax.annotate(lab(m), (t.loc[m, "rebuffer_s"], t.loc[m, "avg_bitrate_kbps"]), fontsize=8,
                        xytext=(5, 4), textcoords="offset points")
    ax.set(xlabel="freeze time per video after start (s)  - lower is better",
           ylabel="average quality (kbps) - higher is better", title="Final test: quality vs freezing")
    ax.set_xscale("symlog"); fig.tight_layout(); fig.savefig(out / "tradeoff.png", dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dqn-dir", default="dqn_final")
    ap.add_argument("--from-csv", action="store_true",
                    help="recompute tables and plots from results/test/per_video.csv without playing the videos again")
    args = ap.parse_args()
    out = config.RESULTS_DIR / "test"
    out.mkdir(parents=True, exist_ok=True)

    if args.from_csv:
        per_video = pd.read_csv(out / "per_video.csv")
        missing = [p for p in rule_players() if p.name not in set(per_video.player)]
        if missing:
            env = make_env("test")
            print("playing rule-based players missing from the CSV:", [p.name for p in missing], flush=True)
            per_video = pd.concat([per_video] + [evaluate_player(p, env=env) for p in missing], ignore_index=True)
            per_video.to_csv(out / "per_video.csv", index=False)
    else:
        env = make_env("test")
        print(f"test: {len(env.traces)} recordings, {len(eval_episodes(env))} videos", flush=True)
        per_video = add_seed_means(run_all(env, config.RESULTS_DIR / args.dqn_dir))
        per_video.to_csv(out / "per_video.csv", index=False)

    table = summary(per_video)
    table.to_csv(out / "summary.csv")
    summary(per_video[per_video.player.isin(MAIN)], ("player", "dataset")).to_csv(out / "by_dataset.csv")
    pairs = pd.concat([paired(per_video, "video"), paired(per_video, "recording")], ignore_index=True)
    pairs.to_csv(out / "paired.csv", index=False)
    plots(per_video, table, out)

    pd.set_option("display.width", 200)
    print("\n" + table[["videos", "qoe_per_chunk", "qoe_ci95", "avg_bitrate_kbps", "rebuffer_s", "stalls",
                        "switches"]].to_string())
    print("\nPaired comparisons (same videos):\n" + pairs.to_string(index=False))


if __name__ == "__main__":
    main()
