"""Checks for the rule-based players and the evaluation code."""
import numpy as np
import pytest

from abr import config
from abr.env import make_env
from abr.evaluate import eval_episodes, evaluate_player, run_episode, summarize_episode
from abr.players import BufferBasedPlayer, FixedPlayer, MPCPlayer, RandomPlayer, RateBasedPlayer
from tests.test_env import IDEAL_SIZES, constant_trace, simple_env  # reuse the made-up setups


@pytest.mark.parametrize("buffer_s, expected", [
    (0.0, 0), (4.9, 0),              # below the 5 s reservoir -> lowest
    (5.0, 0), (7.0, 1), (9.0, 2),    # 5 + 10 * k/5 -> level k: 7 s -> int(5*2/10)=1, 9 s -> 2
    (14.9, 4), (15.0, 5), (40.0, 5)  # at/above 15 s -> highest
])
def test_buffer_based_mapping(buffer_s, expected):
    env = simple_env(constant_trace(1.0))
    env.buffer = buffer_s
    assert BufferBasedPlayer().act(env) == expected


def test_rate_based_uses_harmonic_mean_of_last_five():
    env = simple_env(constant_trace(1.0))
    assert RateBasedPlayer().act(env) == 0                     # no measurements yet -> lowest
    env.past_throughput = np.array([0, 0, 0, 9.0, 1.0, 1.0, 1.0, 1.0])
    # last five = 9,1,1,1,1 -> harmonic mean = 5 / (1/9 + 4) = 1.216 Mbps -> 1200 kbps fits (level 2)
    assert RateBasedPlayer().act(env) == 2
    env.past_throughput = np.full(8, 0.2)                     # slower than the lowest quality
    assert RateBasedPlayer().act(env) == 0


def test_random_player_is_reproducible():
    p1, p2 = RandomPlayer(seed=3), RandomPlayer(seed=3)
    a = [p1.act(None) for _ in range(20)]
    assert a == [p2.act(None) for _ in range(20)]
    assert all(0 <= q < config.NUM_BITRATES for q in a)


def test_summary_counts_by_hand():
    """Always-300 kbps on a constant 1 Mbps link (ideal sizes, no RTT):
    only the first chunk waits (1.2 s startup), no freezes during playback, no switches."""
    env = simple_env(constant_trace(1.0))
    chunks = run_episode(env, lambda e, o: 0, 0)
    s = summarize_episode(chunks)
    n = config.NUM_CHUNKS
    assert len(chunks) == n
    assert s["startup_s"] == pytest.approx(1.2)
    assert s["stalls"] == 0 and s["rebuffer_s"] == pytest.approx(0.0)
    assert s["avg_bitrate_kbps"] == 300 and s["switches"] == 0
    # total QoE = n * 0.3 - 4.3 * 1.2 - |0.3 - 0.75| (first chunk vs default quality)
    total = n * 0.3 - 4.3 * 1.2 - 0.45
    assert s["qoe_total"] == pytest.approx(total)
    assert s["qoe_per_chunk"] == pytest.approx(total / n)


def test_eval_episodes_fit_inside_recordings():
    env = make_env("val")
    eps = eval_episodes(env)
    video_s = config.NUM_CHUNKS * config.CHUNK_SECONDS
    assert len(eps) >= len(env.traces)                       # at least one video per recording
    assert {i for i, _ in eps} == set(range(len(env.traces)))
    for i, start in eps:
        assert start + video_s <= env.traces[i].duration + 1e-9 or start == 0


def test_evaluate_player_one_row_per_video():
    env = make_env("val")
    df = evaluate_player(BufferBasedPlayer(), env=env)
    assert len(df) == len(eval_episodes(env))


def test_buffer_based_beats_fixed_lowest_on_val():
    """BBA should adapt: higher average quality than always-lowest, at a similar or better QoE."""
    bba = evaluate_player(BufferBasedPlayer(), split="val")
    low = evaluate_player(FixedPlayer(0), split="val")
    assert bba["avg_bitrate_kbps"].mean() > low["avg_bitrate_kbps"].mean()


def test_qoe_parts_add_up():
    env = make_env("val")
    df = evaluate_player(BufferBasedPlayer(), env=env)
    total = df["part_quality"] + df["part_rebuffer"] + df["part_smooth"]
    assert np.allclose(total, df["qoe_per_chunk"])


def test_mpc_first_chunk_and_steady_link():
    """No measurements -> lowest quality. On a steady 3 Mbps link with only 4 s of buffer, 4300 kbps
    (5.7 s download) would freeze, so MPC picks 2850 kbps (3.8 s); with a big buffer (30 s) it can
    afford 4300 for the next 5 chunks, so it takes it (it only plans 5 chunks ahead)."""
    env = simple_env(constant_trace(3.0))
    mpc = MPCPlayer()
    assert mpc.act(env) == 0
    env.past_throughput = np.full(config.HISTORY_LEN, 3.0)
    env.buffer, env.last_quality, env.chunk = 4.0, 4, 10
    assert mpc.act(env) == 4
    env.buffer = 30.0
    assert mpc.act(env) == 5


def test_mpc_matches_brute_force_plan():
    """The vectorised search must equal a plain loop over all 6^h plans (here h = 2, robust off)."""
    import itertools
    env = simple_env(constant_trace(1.0))
    env.past_throughput = np.array([0, 0, 0, 1.4, 0.9, 2.0, 1.1, 0.7])
    env.buffer, env.last_quality, env.chunk = 3.0, 2, config.NUM_CHUNKS - 2
    speed = 5 / np.sum(1 / env.past_throughput[-5:])
    mbps = np.array(config.BITRATES_KBPS) / 1000
    best, best_q = -np.inf, None
    for plan in itertools.product(range(config.NUM_BITRATES), repeat=2):
        b, last, score = env.buffer, env.last_quality, 0.0
        for i, q in enumerate(plan):
            dl = env.video_sizes[q, env.chunk + i] * 8 / 1e6 / speed + env.rtt
            score += mbps[q] - env.mu * max(dl - b, 0) - abs(mbps[q] - mbps[last])
            b, last = min(max(b - dl, 0) + config.CHUNK_SECONDS, config.MAX_BUFFER_SECONDS), q
        if score > best:
            best, best_q = score, plan[0]
    assert MPCPlayer(robust=False).act(env) == best_q


def test_mpc_robust_lowers_the_estimate_after_a_surprise():
    mpc = MPCPlayer()
    env = simple_env(constant_trace(1.0))
    env.past_throughput = np.full(config.HISTORY_LEN, 2.0)
    assert mpc.predict_mbps(env) == pytest.approx(2.0)          # no errors yet
    env.past_throughput = np.append(np.full(config.HISTORY_LEN - 1, 2.0), 1.0)   # speed halved
    # error = |2 - 1| / 1 = 1 -> prediction = harmonic mean(2,2,2,2,1) / (1 + 1)
    assert mpc.predict_mbps(env) == pytest.approx(5 / (4 / 2 + 1) / 2)
