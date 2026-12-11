"""Side-by-side picture of several players streaming the SAME video over the SAME recording.

For each player: which quality it picked over time, how full its buffer was, and when the video froze
(red). The top panel shows the internet speed of the recording during that time.
Used by scripts/demo.py (PNG + animated GIF) and app.py (Streamlit).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from abr import config  # noqa: E402
from abr.evaluate import run_episode, summarize_episode  # noqa: E402

COLORS = {"DQN": "#185FA5", "rate-based": "#0F6E56", "buffer-based": "#BA7517", "MPC": "#D85A30",
          "near-optimal (knows future)": "#888780", "Q-learning": "#7F77DD"}


def display_name(trace) -> str:
    """Readable name of a recording. FCC file names contain the web address the measuring box
    downloaded from (e.g. 'trace_397686_http---www.facebook.com'); that site is NOT the video
    streamed here, so it is left out."""
    if trace.dataset == "FCC":
        return f"FCC broadband recording {trace.name.split('_')[1]}"
    parts = trace.name.split(".")
    route = parts[1] if len(parts) > 1 else trace.name
    day = trace.name.split("report.")[-1][:10] if "report." in trace.name else ""
    return f"Norway 3G recording ({parts[0]}, {route}, {day})".replace(", )", ")")


def timeline(chunks: pd.DataFrame) -> pd.DataFrame:
    """Add wall-clock times: when each chunk's download started and finished, and any freeze."""
    c = chunks.copy()
    c["t_end"] = (c["download_s"] + c["wait_s"]).cumsum() - c["wait_s"]
    c["t_start"] = c["t_end"] - c["download_s"]
    return c


def buffer_path(chunks: pd.DataFrame, upto: float):
    """Exact buffer level over time: it drains 1 s per second while a chunk downloads (down to 0 =
    frozen), jumps +4 s when the chunk arrives, and drains again while the player waits."""
    xs, ys, b = [0.0], [0.0], 0.0
    for _, r in chunks.iterrows():
        t0, dl, wait = r["t_start"], r["download_s"], r["wait_s"]
        if b > 0:
            xs.append(t0 + min(dl, b)); ys.append(max(b - dl, 0.0))
        xs.append(t0 + dl); ys.append(max(b - dl, 0.0))
        xs.append(t0 + dl); ys.append(max(b - dl, 0.0) + 4.0)
        if wait > 0:
            xs.append(t0 + dl + wait); ys.append(r["buffer_s"])
        b = r["buffer_s"]
    xs, ys = np.array(xs), np.array(ys)
    keep = xs <= upto
    return xs[keep], ys[keep]


def play(env, players: dict, trace_idx: int, start_s: float) -> dict:
    """players: name -> choose(env, obs). Returns name -> per-chunk DataFrame with times."""
    runs = {}
    for name, (choose, reset) in players.items():
        if reset:
            reset()
        runs[name] = timeline(run_episode(env, choose, trace_idx, start_s))
    return runs


def trace_window(trace, start_s: float, length_s: float):
    """Speed of the recording from start_s for length_s seconds (loops like the simulator)."""
    t = trace.times - trace.times[0]
    dur = t[-1]
    grid = np.arange(0, length_s, 0.5)
    pos = (start_s + grid) % dur
    idx = np.searchsorted(t, pos, side="left").clip(1, len(t) - 1)   # sample covers interval ending at t
    return grid, trace.mbps[idx]


def figure(trace, start_s: float, runs: dict, upto: float | None = None, note: str = ""):
    names = list(runs)
    end = max(r["t_end"].iloc[-1] for r in runs.values())
    upto = end if upto is None else upto
    fig, axes = plt.subplots(1 + 2 * len(names), 1, figsize=(11, 2.0 + 2.1 * len(names)), sharex=True,
                             gridspec_kw={"height_ratios": [1.3] + [1, 0.8] * len(names)})
    gx, gv = trace_window(trace, start_s, end)
    m = gx <= upto
    axes[0].fill_between(gx[m], gv[m], step="post", color="#B5D4F4")
    axes[0].plot(gx[m], gv[m], drawstyle="steps-post", color="#185FA5", linewidth=0.8)
    for kbps in config.BITRATES_KBPS:
        axes[0].axhline(kbps / 1000, color="grey", linestyle=":", linewidth=0.5)
    axes[0].set(ylabel="internet\n(Mbps)")
    axes[0].text(0.995, 0.95, "dotted lines = the 6 quality levels (0.3 - 4.3 Mbps)", transform=axes[0].transAxes,
                 ha="right", va="top", fontsize=7.5, color="#5F5E5A")
    axes[0].set_title(f"{display_name(trace)}, video starting at {start_s:.0f} s" +
                      (f"\n{note}" if note else ""), fontsize=10)
    axes[0].set_ylim(0, max(4.6, float(np.percentile(gv, 99)) * 1.1))

    for k, name in enumerate(names):
        r = runs[name]
        col = COLORS.get(name.split(" (seed")[0], "#444441")
        a_q, a_b = axes[1 + 2 * k], axes[2 + 2 * k]
        shown = r[r["t_start"] <= upto]
        for _, row in shown.iterrows():
            a_q.hlines(row["bitrate_kbps"], row["t_start"], min(row["t_end"], upto), color=col, linewidth=2.5)
            if row["rebuffer_s"] > 0 and row["chunk"] > 0:     # freeze during playback (not startup)
                a_q.axvspan(row["t_end"] - row["rebuffer_s"], min(row["t_end"], upto), color="#E24B4A", alpha=0.35)
        a_q.set_ylim(0, 4600)
        a_q.set_yticks([300, 1200, 2850, 4300])
        s = summarize_episode(r[r["t_end"] <= upto]) if (r["t_end"] <= upto).any() else None
        label = name if s is None else (f"{name}\nQoE {s['qoe_per_chunk']:+.2f}/chunk, "
                                       f"{s['stalls']} freeze{'' if s['stalls'] == 1 else 's'} "
                                       f"({s['rebuffer_s']:.1f} s)")
        a_q.set_ylabel("quality\n(kbps)")
        a_q.set_title(label.replace("\n", ":  "), loc="left", fontsize=9, color=col)
        bx, by = buffer_path(r, upto)
        a_b.fill_between(bx, by, color=col, alpha=0.25)
        a_b.plot(bx, by, color=col, linewidth=1)
        a_b.set_ylim(0, 62)
        a_b.set_ylabel("buffer\n(s)")
    axes[-1].set_xlabel("time since the video was requested (s)   red = video frozen   "
                        "(each player's rows end when its last chunk has downloaded)")
    axes[-1].set_xlim(0, end)
    fig.tight_layout()
    return fig
