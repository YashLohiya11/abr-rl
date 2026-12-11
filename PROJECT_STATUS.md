# Project status

**Title (submitted 11 Dec 2026):** Reinforcement Learning-Based Adaptive Bitrate Selection for Video Streaming Using Real Network Traces
**Team:** solo
**Course:** BCSE432E Reinforcement Learning, faculty: Gina George
**Review dates / marking split:** not given yet (faculty will share next week)
**Location on laptop:** Documents\Coding\Projects\RL\abr-rl

## Goal
Train an RL agent that picks video quality per chunk to maximise QoE, and compare it on unseen traces with:
random, rate-based, buffer-based (BBA), RobustMPC (planner), tabular Q-learning, DQN, and a near-optimal ceiling (knows the future).

## Phases
- [x] **0. Setup**: project, packages, data split, data checks (done 11 Dec: laptop venv with Python 3.15 + torch 2.15 CPU, 3 tests pass, first git commit)
- [x] **1. Environment** (`src/abr/env.py`) + hand-checked tests (done 11 Dec)
- [x] **Full check (11 Dec)**: found + fixed a simulator bug (speed samples applied one interval late), a test-set leak, and a val/test mismatch. Simulator now matches Pensieve's exactly (5,586 videos cross-checked); split rebuilt by session; 40 tests pass
- [x] **2. Rule-based players** (fixed, random, rate-based, BBA) + one evaluation harness (done 11 Dec)
- [ ] Lesson questions (all deferred by user until project end)
- [x] **3. Near-optimal ceiling** (`src/abr/optimal.py`, knows the future; done 11 Dec): +0.77 QoE/chunk on val vs +0.28 best rule-based -> real headroom
- [x] **4. Tabular Q-learning** (own code, `src/abr/qlearning.py`; done 11 Dec): ties rate-based on val, beats BBA; unstable because 486 table states are too coarse
- [x] **5. DQN** (Stable-Baselines3, `src/abr/dqn.py`; done 11 Dec): tuned on val (1M steps, lr 1e-4), 3 seeds, val +0.437 vs rate-based +0.281
- [x] **6. Final test + experiment** (done 11 Dec): test run once on 22 recordings / 84 videos; mu sweep (1 / 4.3 / 10, 3 seeds each)
- [x] **Second check (11 Dec)**: added RobustMPC baseline (Pensieve's main one), per-recording headline stats, QoE breakdown, split difficulty table, extra mu seeds, .gitignore keeps the models, clearer plots
- [x] **7. Report, slides, demo, viva prep** (done 11 Dec): report, slides, demo = scripts/demo.py + app.py, notes/viva_prep.md
- [ ] Lesson questions (deferred by user until project end) <- *next, with viva practice*
- [ ] Add review dates / marking split when the faculty shares them; adjust report/slides to the template if one is given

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
| 11 Dec | DQN: MLP 128x128 on the 25-number state, lr 1e-4, replay 200k, batch 64, gamma 0.99, target update 2k steps, epsilon 1 -> 0.02 over 30%, reward x0.1, keep best checkpoint on val every 50k steps; seeds 0,1,2 | Standard SB3 DQN settings scaled to this problem; reward scaling keeps freezes (-80) from blowing up the loss |
| 11 Dec | Ceiling = DP with state merging (0.1 s buckets) + beam of 3 states per (quality, 1 s buffer) group, path replayed in the real env | Exact search over 6^48 paths is impossible; reward-only beam failed on slow traces; beam 1 vs 9 differs by 0.002 QoE/chunk |

| 11 Dec | DQN: 1M steps, lr 1e-4 (chosen on val over 500k steps and lr 5e-5) | Mean best val 0.463 vs 0.407 / 0.449 |
| 11 Dec | Headline = paired per RECORDING (22), not per video (84) | Videos of one recording share its network, so they are not independent |
| 11 Dec | RobustMPC added after the first test run (paper defaults, untuned); no RL setting changed after | Answers "does RL beat a planner that optimises the same QoE?" - reported even though MPC is slightly ahead |

## Final results (test, 22 recordings / 84 videos, run once)
- QoE per chunk: near-optimal 1.203, RobustMPC 0.947, **DQN 0.917** (seeds 0.952 / 0.908 / 0.890), rate-based 0.775, BBA 0.640, Q-learning 0.580, always-300 0.126.
- DQN - rate-based per recording: +0.135 +/- 0.052, 19/22, p = 4e-5 (per video +0.142, 69/84). Gain = quality +0.221, freezes +0.016 (no real change), switches -0.095 (10.3 vs 4.8 per video).
- DQN - RobustMPC per recording: -0.035 +/- 0.037, 5/22, p = 0.07 (not significant); per video MPC better on 57/84. MPC's lead is on FCC; level on Norway.
- Q-learning: tied rate-based on val, clearly worse on test (-0.19, 5/22) = selection over-fitting + coarse table.
- Validation is harder than test (median speed 0.86 vs 1.45 Mbps, results/split_stats.csv): explains the lower val scores.
- mu experiment: mu 1 / 4.3 / 10 -> 1,402 / 1,327 / 920 kbps and 3.65 / 1.14 / 0.56 s frozen per video; seed ranges don't overlap.
- Demo (hard video, 75 s outage): DQN 39.7 s frozen vs 63-70 s for the others, then a wrong jump to 4,300 kbps (known failure).

## Deliverables
- Report (Word/PDF) and slides (PowerPoint/PDF, 16 slides with speaker notes)
- Viva prep: notes/viva_prep.md. Demo: `python scripts/demo.py --pick hard --gif`, `streamlit run app.py`

## Validation results (58 videos, kept for the record)
- Rule-based: rate-based +0.28 QoE/chunk (+/-0.31), BBA +0.05 (+/-0.38), always-300 +0.02 (+/-0.08). See results/baselines_val_summary.csv.
- Near-optimal (knows future): +0.77 (+/-0.22). Gap to optimal, paired per video: rate-based 0.49 (+/-0.24), BBA 0.72 (+/-0.26). See results/headroom_val.csv.
- So a smarter player has real room to improve on the rules; RL's target is to close part of that 0.49 gap.
- Q-learning (mean of 3 seeds): +0.24; vs rate-based -0.04 (+/-0.06) = a tie; seeds 0.26 / 0.18 / 0.29. Val score is slightly optimistic (checkpoint chosen on val); test will be unbiased. See results/comparison_val.csv and results/qlearning_learning_curve.png.
- DQN (final, 1M steps, mean of 3 seeds): +0.437; vs rate-based +0.157 (+/-0.053), 46/58; closes 32% of the gap (33% on test). RobustMPC +0.423.

## Known problems / limits
- DQN does not beat RobustMPC and switches quality about twice as often as rate-based.
- Trace-driven simulation, one video, small test set (22 recordings).
- The pretrained Pensieve-PPO model can NOT be used fairly (it was trained on traces that are in our test split).
- Laptop venv needs `pip install -r requirements.txt` once more for scipy + streamlit (added after setup).
