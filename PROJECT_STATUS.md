# Project status

**Title (submitted 11 Dec 2026):** Reinforcement Learning-Based Adaptive Bitrate Selection for Video Streaming Using Real Network Traces
**Team:** solo
**Course:** BCSE432E Reinforcement Learning, faculty: Gina George
**Review dates / marking split:** not given yet (faculty will share next week)

## Goal
Train an RL agent that picks video quality per chunk to maximise QoE, and compare it on unseen traces with:
random < rate-based < buffer-based (BBA) < tabular Q-learning < DQN < DP-optimal (knows the future).

## Phases
- [ ] **0. Setup**: project, packages, data split, data checks <- *current*
- [ ] 1. Environment (`ABREnv`) + hand-checked tests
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

## Known problems / to check
- Test traces are all Norway 3G; train mixes FCC broadband + Norway. Note this in the report.
