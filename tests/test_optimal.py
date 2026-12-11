"""Checks for the near-optimal (knows-the-future) player."""
import pytest

from abr import config
from abr.env import make_env
from abr.evaluate import eval_episodes, run_episode
from abr.optimal import OptimalPlayer, plan
from abr.players import BufferBasedPlayer, FixedPlayer, RateBasedPlayer
from tests.test_env import constant_trace, simple_env


def test_plan_value_equals_replayed_score():
    """The search simulates exactly: playing its plan in the real env gives the same total reward."""
    env = make_env("val")
    p = OptimalPlayer()
    for i, start in eval_episodes(env)[:3]:
        p.reset()
        chunks = run_episode(env, lambda e, o: p.act(e), i, start)
        assert chunks["reward"].sum() == pytest.approx(p.planned_value, abs=1e-9)


def test_optimal_beats_every_rule_based_player_on_each_video():
    env = make_env("val")
    players = [RateBasedPlayer(), BufferBasedPlayer()] + [FixedPlayer(q) for q in range(config.NUM_BITRATES)]
    opt = OptimalPlayer()
    for i, start in eval_episodes(env)[:3]:
        opt.reset()
        best = run_episode(env, lambda e, o: opt.act(e), i, start)["reward"].sum()
        for p in players:
            p.reset()
            other = run_episode(env, lambda e, o: p.act(e), i, start)["reward"].sum()
            assert best >= other - 1e-9, p.name


def test_very_fast_link_goes_to_top_quality():
    """At 100 Mbps nothing ever freezes, so the best plan climbs to 4300 kbps and stays there."""
    env = simple_env(constant_trace(100.0))
    actions, _ = plan(env)
    assert actions[-1] == config.NUM_BITRATES - 1
    assert actions[5:] == [config.NUM_BITRATES - 1] * (len(actions) - 5)


def test_plan_does_not_change_env():
    env = simple_env(constant_trace(1.0))
    before = (env.seg, env.offset, env.buffer, env.chunk, env.last_quality)
    plan(env)
    assert (env.seg, env.offset, env.buffer, env.chunk, env.last_quality) == before
