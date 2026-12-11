"""Live demo app: pick any held-out test recording and watch the players stream the same video.

Run (from the project root, with the virtual environment active):
    pip install streamlit
    streamlit run app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from stable_baselines3 import DQN

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from abr import config  # noqa: E402
from abr.demo_plot import display_name, figure, play  # noqa: E402
from abr.dqn import DQNPlayer  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.evaluate import eval_episodes, summarize_episode  # noqa: E402
from abr.optimal import OptimalPlayer  # noqa: E402
from abr.players import BufferBasedPlayer, MPCPlayer, RateBasedPlayer  # noqa: E402

DQN_DIR = config.RESULTS_DIR / "dqn_final"

st.set_page_config(page_title="RL video quality demo", layout="wide")
st.title("Reinforcement learning picks the video quality")
st.caption("Trace-driven simulation: each player streams the same 192-second video over the same recorded "
           "internet speed (held-out test data, never used for training). DQN learned by trial and error; "
           "MPC plans with a speed prediction; rate-based and buffer-based are simple rules. Red = the video froze.")


@st.cache_resource
def load():
    env = make_env("test")
    hist = sorted(DQN_DIR.glob("history_seed_*.csv"))
    best = max(hist, key=lambda p: pd.read_csv(p)["val_qoe_per_chunk"].max())
    model = DQN.load(DQN_DIR / f"seed_{best.stem.split('_')[-1]}.zip", device="cpu")
    return env, DQNPlayer(model)


env, dqn = load()
episodes = eval_episodes(env)
labels = [f"{display_name(env.traces[i])} | start {int(s)} s" for i, s in episodes]
choice = st.sidebar.selectbox("Test video", range(len(episodes)), format_func=lambda k: labels[k])
show_opt = st.sidebar.checkbox("Also show the ceiling (knows the future, ~2 s)", value=False)
trace_idx, start = episodes[choice]

rb, bb, mpc = RateBasedPlayer(), BufferBasedPlayer(), MPCPlayer()
players = {"DQN": (lambda e, o: dqn.act_obs(o), None),
           "rate-based": (lambda e, o: rb.act(e), rb.reset),
           "buffer-based": (lambda e, o: bb.act(e), bb.reset),
            "MPC": (lambda e, o: mpc.act(e), mpc.reset)}
if show_opt:
    opt = OptimalPlayer()
    players["near-optimal (knows future)"] = (lambda e, o: opt.act(e), opt.reset)

runs = play(env, players, trace_idx, start)
rows = []
for name, r in runs.items():
    s = summarize_episode(r)
    rows.append({"player": name, "QoE per chunk": round(s["qoe_per_chunk"], 3),
                 "avg quality (kbps)": round(s["avg_bitrate_kbps"]), "freezes": s["stalls"],
                 "frozen (s)": round(s["rebuffer_s"], 1), "quality changes": s["switches"]})
st.dataframe(pd.DataFrame(rows).set_index("player"), width="stretch")
st.pyplot(figure(env.traces[trace_idx], start, runs))
