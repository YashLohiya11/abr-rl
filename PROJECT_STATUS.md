# Project status

**Title (submitted 11 Dec 2026):** Reinforcement Learning-Based Adaptive Bitrate Selection for Video Streaming Using Real Network Traces
**Team:** solo
**Course:** BCSE432E Reinforcement Learning, faculty: Gina George
**Review dates / marking split:** not given yet (faculty will share next week)
**Location on laptop:** Documents\Coding\Projects\RL\abr-rl

## Goal
Train an RL agent that picks video quality per chunk to maximise QoE, and compare it on unseen traces with:
random < rate-based < buffer-based (BBA) < tabular Q-learning < DQN < DP-optimal (knows the future).

## Phases
- [x] **0. Setup**: project, packages, data split, data checks (done 11 Dec: laptop venv with Python 3.15 + torch 2.15 CPU, 3 tests pass, first git commit)
- [x] **1. Environment** (`src/abr/env.py`) + hand-checked tests (done 11 Dec)
- [x] **Full check (11 Dec)**: found + fixed a simulator bug (speed samples applied one interval late), a test-set leak, and a val/test mismatch. Simulator now matches Pensieve's exactly (5,586 videos cross-checked); split rebuilt by session; 40 tests pass
- [x] **2. Rule-based players** (fixed, random, rate-based, BBA) + one evaluation harness (done 11 Dec)
- [ ] Lesson questions (all deferred by user until project end)
- [x] **3. Near-optimal ceiling** (`src/abr/optimal.py`, knows the future; done 11 Dec): +0.77 QoE/chunk on val vs +0.28 best rule-based -> real headroom
- [x] **4. Tabular Q-learning** (own code, `src/abr/qlearning.py`; done 11 Dec): ties rate-based on val, beats BBA; unstable because 486 table states are too coarse
- [x] **5. DQN** (Stable-Baselines3, `src/abr/dqn.py`; done 11 Dec): best RL so far, +0.38 on val (3 seeds), stable learning curve
- [ ] 6. Evaluation on test traces + one experiment (rebuffer penalty sweep) <- *next*
- [ ] 7. Report, PPT, demo, viva prep
- [ ] Optional extra: Streamlit "race" dashboard or own Jio/Airtel traces

## Decisions (with reasons)
| Date | Decision | Why |
|---|---|---|
| 11 Dec | ABR video streaming chosen | Niche, links to CN, light compute, clear baselines |
| 11 Dec | Title without algorithm name | Title is locked; algorithm may change |
| 11 Dec | Data from Pensieve-PPO repo's train/ folder only (59 FCC + 68 raw Norway logs) | Its test/ folder (142 processed Norway traces) overlaps the raw Norway logs (corr 0.98-0.99) = leak |
| 11 Dec | Split by session (FCC recording, or Norway route+day), stratified by dataset+transport, seed 42: train 83 / val 15 / test 22 | Two logs from the same bus trip 4 min apart were near-copies; every split has the same FCC/Norway mix so val predicts test |
| 11 Dec | Drop recordings < 0.2 Mbps average or < 200 s long (7 dropped) | Too slow for any quality / shorter than one video |
| 11 Dec | Reward weights fixed now (mu = 4.3, smooth = 1) | Same as Pensieve; fixed before seeing results |
| 11 Dec | Train on CPU | Small networks; GPU gives no speed-up |
| 11 Dec | Project lives in Documents\Coding\Projects\RL\abr-rl | Next to the faculty mail; setup via setup.bat |
| 11 Dec | Env matches Pensieve's simulator exactly: speed sample covers the interval before it, 48 chunks, RTT added to delay, 0.5 s wait steps, 0.9-1.1 delay noise in training only | Verified chunk by chunk with scripts/crosscheck_pensieve.py (max diff 3e-11 s) |
| 11 Dec | State = 25 numbers (last quality, buffer, 8 past speeds, 8 past download times, 6 next sizes, chunks left), scaled to ~0-1 | Enough history to judge the network trend (Markov property); small scale helps neural nets |
| 11 Dec | Training: random start point + noise. Val/test: one video every 300 s of each recording, no noise | Variety for training; repeatable evaluation with more videos |
| 11 Dec | Report QoE per chunk (Pensieve's unit) + startup delay separately + 95% CI | Comparable to the paper; startup is the same for all methods; shows when differences are noise |
| 11 Dec | Q-learning state = last quality (6) x buffer (9 bins) x harmonic-mean speed (9 bins) = 486 states; alpha 0.1, gamma 0.99, epsilon 1.0 -> 0.05 over 70% of 50k episodes; keep best checkpoint on val; seeds 0,1,2 | Small enough for a table; shrinking alpha (1/visits^0.6) tried, did not help |
| 11 Dec | DQN: MLP 128x128 on the 25-number state, lr 1e-4, replay 200k, batch 64, gamma 0.99, target update 2k steps, epsilon 1 -> 0.02 over 30%, reward x0.1, 500k steps, keep best checkpoint on val every 25k steps; seeds 0,1,2 | Standard SB3 DQN settings scaled to this problem; reward scaling keeps freezes (-80) from blowing up the loss |
| 11 Dec | Ceiling = DP with state merging (0.1 s buckets) + beam of 3 states per (quality, 1 s buffer) group, path replayed in the real env | Exact search over 6^48 paths is impossible; reward-only beam failed on slow traces; beam 1 vs 9 differs by 0.002 QoE/chunk |

## Results so far (validation, 58 videos)
- Rule-based: rate-based +0.28 QoE/chunk (+/-0.31), BBA +0.05 (+/-0.38), always-300 +0.02 (+/-0.08). See results/baselines_val_summary.csv.
- Near-optimal (knows future): +0.77 (+/-0.22). Gap to optimal, paired per video: rate-based 0.49 (+/-0.24), BBA 0.72 (+/-0.26). See results/headroom_val.csv.
- So a smarter player has real room to improve on the rules; RL's target is to close part of that 0.49 gap.
- Q-learning (mean of 3 seeds): +0.24; vs rate-based -0.04 (+/-0.06) = a tie; seeds 0.26 / 0.18 / 0.29. Val score is slightly optimistic (checkpoint chosen on val); test will be unbiased. See results/comparison_val.csv and results/qlearning_learning_curve.png.
- DQN (mean of 3 seeds): +0.38; vs rate-based +0.10 (+/-0.17); seeds 0.40 / 0.42 / 0.33; closes ~20% of the gap to optimal. Seed 0 alone is clearly better than rate-based (+0.12 +/-0.07). Learning curve far more stable than Q-learning (results/learning_curves.png).

## Known problems / to check
- Agents must be trained with 3+ seeds and compared per video (paired), with confidence intervals.
- Optional extra baseline: MPC (Pensieve's main baseline). The pretrained Pensieve-PPO model can NOT be used fairly (it was trained on traces that are in our test split).
