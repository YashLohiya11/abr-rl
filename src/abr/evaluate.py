"""Run a player over a split and collect the results.

The same functions evaluate every method (rule-based players now, RL agents later), so all are
measured identically:
  - no random noise, fixed start points
  - each recording gives one video every EVAL_START_STEP_S seconds (start 0 s, 300 s, 600 s, ...),
    as long as the video fits inside the recording
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from abr import config
from abr.env import ABREnv, make_env


def eval_episodes(env: ABREnv) -> list[tuple[int, float]]:
    """All (trace_idx, start_s) pairs used for evaluation on this env's traces."""
    video_s = config.NUM_CHUNKS * config.CHUNK_SECONDS
    episodes = []
    for i, trace in enumerate(env.traces):
        last_start = max(trace.duration - video_s, 0.0)
        for start in np.arange(0.0, last_start + 1e-9, config.EVAL_START_STEP_S):
            episodes.append((i, float(start)))
    return episodes


def run_episode(env: ABREnv, choose, trace_idx: int, start_s: float = 0.0) -> pd.DataFrame:
    """Stream one video. `choose(env, obs) -> quality`. Returns one row per chunk."""
    obs, _ = env.reset(options={"trace_idx": trace_idx, "start_s": start_s})
    rows, terminated = [], False
    while not terminated:
        quality = choose(env, obs)
        obs, reward, terminated, _, info = env.step(quality)
        rows.append({**info, "reward": reward})
    return pd.DataFrame(rows)


def summarize_episode(chunks: pd.DataFrame) -> dict:
    """Per-video numbers. QoE is reported PER CHUNK (average), the unit used in the Pensieve paper.
    The first chunk's wait is startup delay, reported separately from freezes during playback."""
    after_start = chunks["rebuffer_s"].iloc[1:]
    return {
        "qoe_per_chunk": chunks["reward"].mean(),
        "qoe_total": chunks["reward"].sum(),
        "avg_bitrate_kbps": chunks["bitrate_kbps"].mean(),
        "startup_s": chunks["rebuffer_s"].iloc[0],
        "rebuffer_s": after_start.sum(),
        "stalls": int((after_start > 0).sum()),
        "switches": int((chunks["bitrate_kbps"].diff().fillna(0) != 0).sum()),
        # the three parts of the QoE, per chunk (they add up to qoe_per_chunk)
        "part_quality": chunks["reward_quality"].mean(),
        "part_rebuffer": chunks["reward_rebuffer"].mean(),
        "part_smooth": chunks["reward_smooth"].mean(),
    }


def evaluate(choose, name: str, split: str = "val", env: ABREnv | None = None, reset=None) -> pd.DataFrame:
    """One row per evaluation video. `choose(env, obs) -> quality`; `reset()` is called before each video."""
    env = env or make_env(split)
    rows = []
    for trace_idx, start in eval_episodes(env):
        if reset:
            reset()
        chunks = run_episode(env, choose, trace_idx, start)
        trace = env.traces[trace_idx]
        rows.append({"player": name, "trace": trace.name, "dataset": trace.dataset,
                     "start_s": start, **summarize_episode(chunks)})
    return pd.DataFrame(rows)


def evaluate_player(player, split: str = "val", env: ABREnv | None = None) -> pd.DataFrame:
    """Evaluate a rule-based player (see abr.players)."""
    return evaluate(lambda e, o: player.act(e), player.name, split, env, reset=player.reset)


def summary_table(per_video: pd.DataFrame, by_dataset: bool = False) -> pd.DataFrame:
    """Average over videos for each player (and dataset), best QoE first.
    qoe_ci95 = 95% confidence interval half-width of the mean QoE per chunk."""
    keys = ["player", "dataset"] if by_dataset else ["player"]
    g = per_video.groupby(keys)
    table = g.agg(
        videos=("qoe_per_chunk", "size"),
        qoe_per_chunk=("qoe_per_chunk", "mean"),
        avg_bitrate_kbps=("avg_bitrate_kbps", "mean"),
        startup_s=("startup_s", "mean"),
        rebuffer_s=("rebuffer_s", "mean"),
        stalls=("stalls", "mean"),
        switches=("switches", "mean"),
    )
    table.insert(2, "qoe_ci95", 1.96 * g["qoe_per_chunk"].std() / np.sqrt(g["qoe_per_chunk"].size()))
    return table.sort_values("qoe_per_chunk", ascending=False).round(3)
