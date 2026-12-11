"""Demo: DQN vs the rule-based players on one held-out test video, side by side.

Usage:
    python scripts/demo.py                       # "hard network" pick: where the rules freeze the most
    python scripts/demo.py --pick typical        # the median of the videos DQN wins against rate-based
    python scripts/demo.py --trace 3 --start 300 # a specific test recording (index) and start time
    python scripts/demo.py --gif                 # also writes an animated GIF (backup for a live demo)
Outputs: results/demo/demo_<trace>_<start>.png (+ .gif)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.demo_plot import figure, play  # noqa: E402
from abr.dqn import DQNPlayer  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.players import BufferBasedPlayer, MPCPlayer, RateBasedPlayer  # noqa: E402


def best_dqn_path(dqn_dir: Path) -> Path:
    """The seed with the best validation score (chosen on validation, never on test)."""
    best = max(dqn_dir.glob("history_seed_*.csv"), key=lambda p: pd.read_csv(p)["val_qoe_per_chunk"].max())
    return dqn_dir / f"seed_{best.stem.split('_')[-1]}.zip"


def pick_video(env, pick="hard"):
    """Choose a test video for the demo from the saved test results.
    'typical': the median of the videos where DQN beats rate-based.
    'hard':    the video where rate-based and BBA together freeze the longest (shows the difference best;
               it is NOT an average case, and the picture says so)."""
    per_video = pd.read_csv(config.RESULTS_DIR / "test" / "per_video.csv")
    w = per_video.pivot_table(index=["trace", "start_s"], columns="player", values="qoe_per_chunk")
    if pick == "typical":
        d = (w["DQN"] - w["rate-based"]).sort_values()
        wins = d[d > 0]
        trace, start = wins.index[len(wins) // 2]
        note = "Typical example: the median of the test videos where DQN beats rate-based"
    else:
        f = per_video.pivot_table(index=["trace", "start_s"], columns="player", values="rebuffer_s")
        trace, start = (f["rate-based"] + f["buffer-based"]).idxmax()
        note = "Hard-network example: the test video where the rule-based players freeze the most (not an average case)"
    idx = [t.name for t in env.traces].index(trace)
    return idx, float(start), note


def players(dqn_dir):
    dqn = DQNPlayer(DQN.load(best_dqn_path(dqn_dir), device="cpu"))
    rb, bb, mpc = RateBasedPlayer(), BufferBasedPlayer(), MPCPlayer()
    return {"DQN": (lambda e, o: dqn.act_obs(o), None),
            "rate-based": (lambda e, o: rb.act(e), rb.reset),
            "buffer-based": (lambda e, o: bb.act(e), bb.reset),
            "MPC": (lambda e, o: mpc.act(e), mpc.reset)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=int, default=None)
    ap.add_argument("--pick", choices=["hard", "typical"], default="hard")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--dqn-dir", default="dqn_final")
    args = ap.parse_args()

    env = make_env("test")
    if args.trace is not None:
        idx, start, note = args.trace, args.start, ""
    else:
        idx, start, note = pick_video(env, args.pick)
    runs = play(env, players(config.RESULTS_DIR / args.dqn_dir), idx, start)
    trace = env.traces[idx]
    out = config.RESULTS_DIR / "demo"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"demo_{args.pick if args.trace is None else 'video'}_{idx}_{int(start)}"

    fig = figure(trace, start, runs, note=note)
    fig.savefig(out / f"{stem}.png", dpi=120)
    plt.close(fig)
    print("saved", out / f"{stem}.png")
    for name, r in runs.items():
        print(f"  {name:13s} QoE/chunk {r['reward'].mean():+.3f}  avg {r['bitrate_kbps'].mean():.0f} kbps  "
              f"freezes {(r['rebuffer_s'].iloc[1:] > 0).sum()} ({r['rebuffer_s'].iloc[1:].sum():.1f} s)")

    if args.gif:
        end = max(r["t_end"].iloc[-1] for r in runs.values())
        times = np.linspace(end / 40, end, 40)
        fig = figure(trace, start, runs, note=note)

        def draw(t):
            fig.clf()
            new = figure(trace, start, runs, upto=t, note=note)
            new.canvas.draw()
            img = np.asarray(new.canvas.buffer_rgba())
            plt.close(new)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(img)
            ax.axis("off")

        FuncAnimation(fig, draw, frames=times).save(out / f"{stem}.gif", writer=PillowWriter(fps=4))
        plt.close(fig)
        print("saved", out / f"{stem}.gif")


if __name__ == "__main__":
    main()
