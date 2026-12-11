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
- [ ] Lesson 1 questions + glossary (first 7 terms) <- *pending from you*
- [x] **1. Environment** (`src/abr/env.py`) + 14 hand-checked tests (done 11 Dec; 17 tests pass)
- [ ] Lesson 2 check questions (MDP) <- *current*
- [ ] 2. Simple players (random, lowest, highest, rate-based, BBA)
- [ ] 3. DP-optimal upper limit
- [ ] 4. Tabular Q-learning (own code)
- [ ] 5. DQN (Stable-Baselines3), 3+ seeds
- [ ] 6. Evaluation on test traces + one experiment (rebuffer penalty sweep)
- [ ] 7. Report, PPT, demo, viva prep
- [ ] Optional extra: Streamlit "race" dashboard or own Jio/Airtel traces

## Decisions (with reasons)
| Date | Decision | Why |
|---|---|---|
| 11 Dec | ABR video streaming chosen | Niche, links to CN, light compute, clear baselines |
| 11 Dec | Title without algorithm name | Title is locked; algorithm may change |
| 11 Dec | Data from Pensieve-PPO repo (127 train / 142 test traces) | Original Pensieve traces are only on Dropbox; this copy is on GitHub and reproducible |
| 11 Dec | Train/val split 80/20 from training traces, seed 42; test kept untouched | Tune on val, report on test only |
| 11 Dec | Drop traces with average < 0.2 Mbps | Below the lowest quality (0.3 Mbps) every player freezes; they teach nothing |
| 11 Dec | Reward weights fixed now (mu = 4.3, smooth = 1) | Same as Pensieve; fixed before seeing results |
| 11 Dec | Train on CPU | Small networks; GPU gives no speed-up |
| 11 Dec | Project lives in Documents\Coding\Projects\RL\abr-rl | Next to the faculty mail; setup via setup.bat |
| 11 Dec | Env: RTT 0.08 s, 95% payload, buffer cap 60 s, trace loops, first chunk's wait counts as freeze | Same rules as Pensieve's simulator so results are comparable |
| 11 Dec | State = 25 numbers (last quality, buffer, 8 past speeds, 8 past download times, 6 next sizes, chunks left), scaled to ~0-1 | Enough history to judge the network trend (Markov property); small scale helps neural nets |
| 11 Dec | Training starts at a random point in the trace; val/test start at the beginning | Variety for training; repeatable evaluation |

## Known problems / to check
- Fixed-quality check (val): always-300 kbps scores best (+3.7 QoE/video); higher fixed qualities freeze a lot. Adaptive players must beat +3.7.
- Test traces are all Norway 3G; train mixes FCC broadband + Norway. Note this in the report.
- setup_log.txt went into the first git commit; it is now in .gitignore (untrack later with `git rm --cached setup_log.txt`).
