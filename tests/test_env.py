"""Checks for the streaming environment. Each test compares the code with a result worked out by hand.

To keep the hand maths simple, most tests use:
  - made-up traces with a known constant speed
  - "ideal" chunk sizes: exactly bitrate x 4 s (e.g. 300 kbps -> 1.2 Mbit per chunk)
  - no RTT and no header overhead (rtt=0, payload_fraction=1)
"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from abr import config
from abr.env import OBS_SIZE, ABREnv, make_env
from abr.traces import Trace

IDEAL_SIZES = np.array([[kbps * 1000 * config.CHUNK_SECONDS / 8] * config.NUM_CHUNKS
                        for kbps in config.BITRATES_KBPS])          # bytes


def constant_trace(mbps, seconds=2000, step=1.0):
    times = np.arange(0, seconds + step, step)
    return Trace("const", times, np.full(len(times), float(mbps)))


def simple_env(trace):
    env = ABREnv([trace], video_sizes=IDEAL_SIZES, random_start=False, rtt=0.0, payload_fraction=1.0)
    env.reset(seed=0)
    return env


# ---------------------------------------------------------------- download + buffer + reward maths
def test_first_two_chunks_by_hand():
    env = simple_env(constant_trace(1.0))
    # Chunk 1 at 300 kbps over 1 Mbps: 1.2 Mbit / 1 Mbps = 1.2 s. Buffer starts empty -> 1.2 s freeze.
    # Reward = 0.3 - 4.3*1.2 - |0.3 - 0.75| = 0.3 - 5.16 - 0.45 = -5.31
    _, r, term, _, info = env.step(0)
    assert info["download_s"] == pytest.approx(1.2)
    assert info["rebuffer_s"] == pytest.approx(1.2)
    assert info["buffer_s"] == pytest.approx(4.0)
    assert r == pytest.approx(-5.31)
    assert not term
    # Chunk 2, same quality: 1.2 s download, buffer 4 -> 2.8 -> +4 = 6.8 s, no freeze, no change.
    _, r, _, _, info = env.step(0)
    assert info["rebuffer_s"] == pytest.approx(0.0)
    assert info["buffer_s"] == pytest.approx(6.8)
    assert r == pytest.approx(0.3)


@pytest.mark.parametrize("mbps, download, rebuffer, buffer_after", [
    (2.0, 3.7, 0.0, 8.3),    # lesson table row 1: safe
    (1.0, 7.4, 0.0, 4.6),    # row 2: close call
    (0.5, 14.8, 6.8, 4.0),   # row 3: freezes 6.8 s
])
def test_bucket_example_from_lesson(mbps, download, rebuffer, buffer_after):
    """Buffer 8 s, download a 1850 kbps chunk (7.4 Mbit) at different speeds."""
    env = simple_env(constant_trace(mbps))
    env.buffer, env.last_quality = 8.0, 3
    _, r, _, _, info = env.step(3)
    assert info["download_s"] == pytest.approx(download)
    assert info["rebuffer_s"] == pytest.approx(rebuffer)
    assert info["buffer_s"] == pytest.approx(buffer_after)
    assert r == pytest.approx(1.85 - 4.3 * rebuffer)


def test_speed_change_during_download():
    """1 Mbps for the first second, then 3 Mbps. A 1.2 Mbit chunk: 1 Mbit in 1 s,
    the remaining 0.2 Mbit at 3 Mbps takes 0.0667 s -> 1.0667 s total.
    A sample (t, v) means speed v during the second that ENDS at t, so the sample at t=1 is 1 Mbps."""
    times = np.arange(0, 100.0)
    mbps = np.where(times <= 1, 1.0, 3.0)
    env = simple_env(Trace("step", times, mbps))
    _, _, _, _, info = env.step(0)
    assert info["download_s"] == pytest.approx(1 + 0.2 / 3)


def test_trace_loops_when_it_runs_out():
    """A 3-second trace at 0.1 Mbps; a 17.2 Mbit chunk needs 172 s, so the trace must loop."""
    env = simple_env(Trace("short", np.array([0.0, 1.0, 2.0, 3.0]), np.full(4, 0.1)))
    _, _, _, _, info = env.step(5)
    assert info["download_s"] == pytest.approx(172.0)


def test_sample_describes_interval_before_it():
    """The off-by-one that the cross-check caught: speed sample k covers (t_{k-1}, t_k].
    Trace: sample at t=0 says 100 Mbps (ignored), at t=1..: 1 Mbps -> a 1.2 Mbit chunk takes 1.2 s."""
    times = np.arange(0, 100.0)
    mbps = np.where(times == 0, 100.0, 1.0)
    env = simple_env(Trace("first", times, mbps))
    _, _, _, _, info = env.step(0)
    assert info["download_s"] == pytest.approx(1.2)


def test_rtt_and_header_overhead():
    """With RTT 0.08 s and 95% payload: 1.2 Mbit at 1 Mbps -> 0.08 + 1.2/0.95 s."""
    env = ABREnv([constant_trace(1.0)], video_sizes=IDEAL_SIZES, random_start=False)
    env.reset(seed=0)
    _, _, _, _, info = env.step(0)
    assert info["download_s"] == pytest.approx(0.08 + 1.2 / 0.95)


# ---------------------------------------------------------------- limits and episode rules
def test_wait_is_in_half_second_steps():
    """Buffer 59.7 s + a 4 s chunk downloaded in 0.3 s -> 63.4 s, 3.4 s too much -> wait 3.5 s -> 59.9 s."""
    env = simple_env(constant_trace(4.0))          # 1.2 Mbit at 4 Mbps = 0.3 s
    env.buffer = 59.7
    _, _, _, _, info = env.step(0)
    assert info["wait_s"] == pytest.approx(3.5)
    assert info["buffer_s"] == pytest.approx(59.9)


def test_start_time_option():
    """start_s=1.0 skips the first (slow) second of the trace."""
    times = np.arange(0, 100.0)
    mbps = np.where(times <= 1, 0.1, 1.0)
    env = ABREnv([Trace("s", times, mbps)], video_sizes=IDEAL_SIZES, random_start=False,
                 rtt=0.0, payload_fraction=1.0)
    env.reset(options={"trace_idx": 0, "start_s": 1.0})
    _, _, _, _, info = env.step(0)
    assert info["download_s"] == pytest.approx(1.2)


def test_delay_noise_stays_in_range_and_is_off_by_default():
    quiet = simple_env(constant_trace(1.0))
    assert quiet.step(0)[4]["download_s"] == pytest.approx(1.2)
    noisy = ABREnv([constant_trace(1.0)], video_sizes=IDEAL_SIZES, random_start=False, rtt=0.0,
                   payload_fraction=1.0, delay_noise=(0.9, 1.1))
    noisy.reset(seed=1)
    times = [noisy.step(0)[4]["download_s"] for _ in range(20)]
    assert all(1.08 - 1e-9 <= t <= 1.32 + 1e-9 for t in times) and len(set(times)) > 1


def test_buffer_never_exceeds_max_and_player_waits():
    env = simple_env(constant_trace(100.0))        # very fast internet
    waited = 0.0
    for _ in range(config.NUM_CHUNKS):
        _, _, term, _, info = env.step(0)
        assert info["buffer_s"] <= config.MAX_BUFFER_SECONDS + 1e-9
        waited += info["wait_s"]
    assert waited > 0, "with fast internet the buffer must fill up and the player must wait"
    assert term


def test_episode_ends_after_last_chunk():
    env = simple_env(constant_trace(5.0))
    for i in range(config.NUM_CHUNKS):
        _, _, term, trunc, _ = env.step(2)
        assert term == (i == config.NUM_CHUNKS - 1)
        assert not trunc
    with pytest.raises(RuntimeError):
        env.step(0)


def test_invalid_action_rejected():
    env = simple_env(constant_trace(1.0))
    with pytest.raises(ValueError):
        env.step(6)


# ---------------------------------------------------------------- observation + Gymnasium rules
def test_observation_shape_and_range():
    env = simple_env(constant_trace(1.0))
    obs, *_ = env.step(0)
    assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert obs[0] == pytest.approx(300 / 4300)               # last quality
    assert obs[1] == pytest.approx(4.0 / 60)                 # buffer
    assert obs[2 + config.HISTORY_LEN - 1] == pytest.approx(1.0 / 5)   # newest speed 1 Mbps / 5


def test_passes_gymnasium_checker():
    check_env(make_env("val"), skip_render_check=True)


def test_train_env_uses_noise_and_eval_env_does_not():
    assert make_env("train").delay_noise == config.DELAY_NOISE
    assert make_env("val").delay_noise is None and not make_env("val").random_start


def test_same_seed_same_episode():
    def run(seed):
        env = make_env("train")
        env.reset(seed=seed)
        rng = np.random.default_rng(1)
        return [env.step(int(rng.integers(6)))[1] for _ in range(config.NUM_CHUNKS)]
    assert run(7) == run(7)
    assert run(7) != run(8)


# ---------------------------------------------------------------- sanity on real data
def test_extreme_players_on_real_traces():
    """Always-lowest must freeze far less than always-highest; always-highest must have higher quality."""
    env = make_env("val")
    totals = {}
    for q in (0, 5):
        rebuf, rewards = 0.0, 0.0
        for i in range(len(env.traces)):
            env.reset(options={"trace_idx": i})
            for _ in range(config.NUM_CHUNKS):
                _, r, _, _, info = env.step(q)
                rebuf += info["rebuffer_s"]
                rewards += r
        totals[q] = (rebuf, rewards)
    assert totals[0][0] < totals[5][0]
    assert totals[0][1] > totals[5][1], "on these slow traces, always-highest should score worse"


@pytest.mark.skipif(not __import__("os").environ.get("PENSIEVE_PPO_SRC"),
                    reason="set PENSIEVE_PPO_SRC=path/to/Pensieve-PPO/src to run the reference cross-check")
def test_matches_pensieve_reference():
    import subprocess, sys, os
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts" / "crosscheck_pensieve.py"
    r = subprocess.run([sys.executable, str(script), "--pensieve", os.environ["PENSIEVE_PPO_SRC"]],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
