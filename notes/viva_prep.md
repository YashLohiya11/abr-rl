# Viva preparation

Short answers to the questions an examiner is likely to ask. Every number is from `results/`.
Practise saying each answer in your own words; don't read it out.

## 1. The project in two sentences

A video player has to choose the quality of each 4-second chunk without knowing the future internet
speed. I wrote a simulator that replays real recorded internet speeds, trained a DQN agent to make that
choice, and compared it fairly with rule-based players, a model-based planner (RobustMPC) and a
near-optimal planner that knows the future.

**Headline (test set, 22 unseen recordings, 84 videos):** DQN beats the simple rate-based rule by
+0.135 QoE per chunk (per recording, 95% CI +/-0.052, better on 19/22 recordings, Wilcoxon p = 4e-5).
It is close to RobustMPC but slightly behind it (-0.035 +/-0.037 per recording, not significant;
per video MPC is better on 57/84). The DQN gain comes from **higher picture quality at about the
same freeze time**, and DQN switches quality about twice as often as rate-based.

## 2. RL basics applied to this problem (MDP)

| Part | In this project |
|---|---|
| State s | 25 numbers: last quality, buffer (s), last 8 download speeds, last 8 download times, sizes of the next chunk at all 6 qualities, chunks left (all scaled to about 0-1) |
| Action a | one of 6 qualities: 300, 750, 1200, 1850, 2850, 4300 kbps (discrete) |
| Reward r | QoE of the chunk = bitrate (Mbps) - 4.3 x freeze time (s) - abs(change in bitrate) (Mbps) |
| Transition P | the simulator: download at the recorded speed, buffer drains, +4 s per chunk; unknown to the agent (model-free) |
| Episode | one video = 48 chunks (192 s), then terminal |
| gamma | 0.99 |

**Is the state Markov?** Not exactly. The true next speed depends on the network's hidden condition, so
this is really a partially observable problem. The 8 past speeds and download times act as a
short memory that makes the state *approximately* Markov, the same choice Pensieve made. That is
enough in practice; a recurrent network (LSTM) would be the next step.

**Why gamma = 0.99 with only 48 steps?** 0.99^48 = 0.62, so a chunk at the end of the video still
counts 62% as much as the next one. The agent must care about the future: filling the buffer now
avoids a freeze 30 s later. A small gamma (e.g. 0.5) would make it greedy for quality now.

**Why is the reward the same as the score?** Because QoE is exactly what we want to maximise. The
risk is that the agent is judged only on what it was trained for; that is why the mu experiment
(section 6) checks how the behaviour changes when the reward weights change.

**Why model-free RL?** The agent never sees the simulator's rules or the future speeds; it learns from
(state, action, reward, next state) samples only. MPC, by contrast, uses a model (a speed prediction
plus the buffer equations).

## 3. Q-learning (tabular, written from scratch)

- Update: `Q[s,a] <- Q[s,a] + alpha (r + gamma max_a' Q[s',a'] - Q[s,a])`, alpha 0.1, gamma 0.99.
- The 25 numbers are reduced to 486 states: last quality (6) x buffer bin (9) x estimated speed bin (9).
- Exploration: epsilon-greedy, epsilon 1.0 -> 0.05 over 70% of training. 50,000 training videos per
  seed (2.4 M steps, more experience than DQN got).
- Only ~355 of the 486 states were ever visited (~2,000 of 2,916 state-action pairs), some only once.
- **Result:** it tied rate-based on validation (-0.04 +/-0.06) but lost on test (-0.19 per video,
  -0.19 per recording, better on only 5/22 recordings), and the three seeds range 0.49-0.68: unstable.
- **Why it fails:** coarse bins throw away information (it can't see the next chunk sizes or the speed
  trend), there is no generalisation between neighbouring states, and it switches quality about 21
  times per video (the smoothness penalty eats its score). Picking the best checkpoint of a noisy
  validation curve also flattered it on validation: a clear example of overfitting to the selection
  set. This is the motivation for function approximation (DQN).

## 4. DQN (Stable-Baselines3)

- A neural network (25 inputs -> 128 -> 128 -> 6 outputs) estimates Q(s, a) for all 6 actions at once.
- **Replay buffer** (200,000 transitions, batches of 64): breaks the correlation between consecutive
  chunks of the same video and reuses each experience many times.
- **Target network** (copied every 2,000 steps): the learning target `r + gamma max Q_target(s', a')` stays
  fixed for a while, so the network is not chasing a target that moves with every update.
- **Exploration:** epsilon falls from 1.0 to 0.02 over the first 30% of the 1 M steps, then stays at 0.02.
- **Reward x 0.1:** keeps Q-values in a small range (a freeze can cost -40 per chunk unscaled), which keeps
  gradients and the Huber loss well behaved. Scaling the reward by a constant does not change the best
  policy.
- **Training noise:** download times are multiplied by random 0.9-1.1 during training only, and every
  episode starts at a random point of a random training recording, so it cannot memorise traces.
- **Checkpoint selection = early stopping:** every 50,000 steps the greedy policy is scored on the 58
  validation videos and the best checkpoint is kept. Test data was never used for any choice.
- **Tuning (validation only):** 500k steps vs 1M steps at lr 1e-4 vs 1M steps at lr 5e-5, two seeds each;
  1M steps at lr 1e-4 was best (0.463 vs 0.449 vs 0.407). Seed 2 was trained afterwards with the locked
  settings. DQN closed 32% of the rate-based-to-ceiling gap on validation and 33% on test, so the
  validation choice did not over-fit.

**Why DQN and not A3C/PPO (Pensieve uses A3C)?** The action space is small and discrete, which is
exactly what DQN is built for, and DQN's replay buffer makes it sample-efficient on one CPU. Pensieve's
A3C needs many parallel workers. Comparing with PPO/A3C is listed as future work.

**Why did DQN jump to 4300 kbps right after the outage (demo)?** Likely reason (a hypothesis, not
proven): right after the connection came back the speed history was full of near-zero values plus one
good value; long outages are rare in training, so the network had seen few states like this and its
Q-value for the top quality was too high. Q-learning
methods are known to *over-estimate* Q-values (the max in the target picks noise upwards); Double DQN
is the standard fix and is future work. It's an honest failure case: it caused a second short freeze.

## 5. Fair evaluation (what an examiner will poke)

- **Data split by session**, not by file: all logs of one Norway route on one day go to the same split,
  so the test set has no near-copies of training data. `check_leakage.py` finds no leak.
- Pensieve-PPO's own `test/` folder was dropped: it is cut from the same raw logs as its training folder
  (correlation 0.98-0.99). So my numbers are **not** directly comparable to the Pensieve paper's numbers.
- **Simulator correctness:** `crosscheck_pensieve.py` replays 5,586 videos in both my simulator and
  Pensieve's; the largest difference is 3e-11 s. An earlier off-by-one bug was found this way and fixed.
- **Paired statistics:** every method plays the same videos, so differences are computed per video and
  per recording. Per recording is the stricter unit (videos from one recording share a network), so it
  is the headline. The bars in the bar chart overlap because recordings differ a lot in difficulty; the
  paired test removes that.
- **Validation is harder than test** (`results/split_stats.csv`): median speed 0.86 vs 1.45 Mbps, more
  time below 0.3 Mbps (5.4% vs 4.1%). That is why every method scores lower on validation. It is the
  luck of a small split, not a leak.
- **Startup is 1.52 s for every method** on test: with no measurements yet, every player picks the lowest
  quality for chunk 1, so the startup wait is the same and doesn't change the ranking.
- **The ceiling is "near-optimal"**: a search with a beam (it keeps the best 3 paths per buffer level),
  so it is a slightly low estimate of the true optimum. Beam 1/3/9 gave 0.674/0.675/0.676 on validation.
  No method beat it on any video.
- **Baselines were not tuned** (standard settings from the papers). RobustMPC was added after the main
  test run; it was not tuned either, and DQN was not changed afterwards.

## 6. Experiment: the freeze penalty mu

DQN retrained with mu = 1 and mu = 10 (3 seeds each), all played on the 84 test videos
(`results/experiment_mu.csv`):

| mu in training | Avg quality (kbps) | Freeze time per video (s) |
|---|---|---|
| 1 | 1,402 (seeds 1,375-1,424) | 3.65 (2.20-4.55) |
| 4.3 | 1,327 (1,309-1,350) | 1.14 (0.99-1.37) |
| 10 | 920 (735-1,151) | 0.56 (0.41-0.69) |

The seed ranges don't overlap, so the effect is real. Lesson: **the reward defines the behaviour**: the
same algorithm gives a "data-saver" or an "HD-at-all-costs" player depending on one number. Each agent
scores best under the reward it was trained with (mu = 4.3 gets 0.917 at mu = 4.3; mu = 1 gets 0.790,
mu = 10 gets 0.583).

## 7. Where the DQN gain comes from (test, per chunk, vs rate-based)

| Part of QoE | DQN | rate-based | difference |
|---|---|---|---|
| + quality | 1.327 | 1.106 | **+0.221** |
| - freezes | -0.239 | -0.255 | +0.016 (about equal) |
| - quality changes | -0.171 | -0.076 | **-0.095** |
| = QoE | 0.917 | 0.775 | +0.142 |

Rate-based picks the highest quality *below* its speed estimate with no look-ahead, so it is too
cautious when the buffer is full. DQN learned to use the buffer: it streams ~220 kbps higher at the same
freeze time. Its weakness is switching (10.3 switches per video vs 4.8; the near-optimal planner only 2.6).
Against RobustMPC: MPC streams a bit higher (1,373 vs 1,327 kbps) but freezes more (1.47 vs 1.14 s per
video); overall MPC is slightly ahead.

## 8. Limitations (say them before they're asked)

1. Trace-driven **simulation**, not a real video player and network (same as the Pensieve paper's main
   results). Real players also have startup/seek logic, different chunk lengths and TCP effects.
2. One video (EnvivioDash3, 6 qualities); a different ladder would need retraining.
3. 22 test recordings is a small test set; per-recording confidence intervals are wide.
4. DQN does not beat RobustMPC; it switches quality more often and can over-react after an outage.
5. QoE is a formula, not real viewer opinion.

## 9. Future work

Double/Dueling DQN (over-estimation), PPO or A3C (as in Pensieve), an LSTM state, a smoothness-aware
action (only allow +/-1 level), more test recordings, and testing on a real player (dash.js).

## 10. Know your own code

Be ready to explain
every file in `src/abr/` and to change a setting live (e.g. run `python scripts/demo.py --pick typical`
or pick another video in `streamlit run app.py`).
