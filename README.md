# Reinforcement Learning-Based Adaptive Bitrate Selection for Video Streaming Using Real Network Traces

Course project, BCSE432E Reinforcement Learning (VIT, Winter 2026-27).

![The trained agent and three other players on the same connection](results/demo/demo_hard_9_1500.gif)

*The hardest test video: the connection drops for over a minute. The agent (DQN) freezes for 40 s, the
other three players for 63 to 70 s. This is not an average case. The average results are [below](#results-final-test-22-held-out-recordings-84-videos).*

An agent learns to choose the quality (bitrate) of each video chunk so that the video looks sharp,
doesn't freeze and doesn't keep changing quality. It is trained and tested in a simulator that replays
real recordings of internet speed. It is compared against simple rule-based players, a model-based
planner (RobustMPC) and a near-optimal planner that knows the future.

## Setup (Windows, PowerShell)

```powershell
# 1. Create and activate a virtual environment (Python 3.11 or newer; tested on 3.13 Linux and 3.15 Windows)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch CPU build first (small download; our networks are tiny, GPU not needed)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install everything else
pip install -r requirements.txt

# 4. Get the data (traces + video chunk sizes) and build data/
git clone --depth 1 https://github.com/godka/Pensieve-PPO.git ..\Pensieve-PPO
python scripts\prepare_data.py --source ..\Pensieve-PPO\src

# 5. Check everything works
python -m pytest -q
python scripts\check_leakage.py
python scripts\evaluate_baselines.py
```

## Project layout

| Path | What it holds |
|---|---|
| `src/abr/config.py` | All fixed settings (bitrate ladder, simulator constants, reward weights, split rules, seed) |
| `src/abr/traces.py` | Loading traces and video chunk sizes |
| `src/abr/env.py` | **The streaming simulator** (Gymnasium environment `ABREnv`) - the core of the project |
| `src/abr/players.py` | Rule-based players: fixed, random, rate-based, buffer-based (BBA), RobustMPC |
| `src/abr/evaluate.py` | One evaluation harness used for every method (same videos, same metrics) |
| `scripts/prepare_data.py` | Builds `data/` and the train/val/test split (by session, stratified) |
| `scripts/crosscheck_pensieve.py` | Proves the simulator matches the Pensieve reference simulator chunk by chunk |
| `scripts/check_leakage.py` | Proves no test recording is a copy of a training recording |
| `scripts/evaluate_baselines.py` | Scores the rule-based players on validation |
| `scripts/split_stats.py` | How hard each split is (explains why validation scores are lower than test) |
| `src/abr/optimal.py`, `scripts/evaluate_optimal.py` | Near-optimal player that knows the future (the ceiling) |
| `src/abr/qlearning.py`, `scripts/train_qlearning.py` | Tabular Q-learning written from scratch |
| `src/abr/dqn.py`, `scripts/train_dqn.py` | DQN (Stable-Baselines3) and its training with validation checkpoints |
| `scripts/compare_val.py` | Paired comparison of every method on validation + learning curves |
| `scripts/evaluate_test.py` | The one final evaluation on the held-out test recordings |
| `scripts/experiment_mu.py` | Experiment: effect of the freeze penalty in the reward |
| `scripts/demo.py`, `app.py`, `src/abr/demo_plot.py` | Demo: DQN vs rules on one video (PNG/GIF, or live in Streamlit) |
| `tests/` | Automatic checks (`python -m pytest -q`) |
| `notes/` | Glossary and viva preparation |
| `results/` | Plots and result tables |

## Data and split

- Source: the `train/` folder of [godka/Pensieve-PPO](https://github.com/godka/Pensieve-PPO):
  59 FCC broadband recordings (US, 5 s samples) and 68 raw Norway 3G logs (bus, tram, metro, ferry,
  train, car; 1 s samples).
- Its `test/` folder (142 processed Norway traces) is **not used**: several of them are cut from the
  same raw Norway logs that are in its training folder (correlation 0.98-0.99), so it would leak
  training data into the test.
- Dropped: recordings slower than 0.2 Mbps on average or shorter than 200 s (7 dropped).
- Split **by session** (an FCC recording, or all Norway logs of one route on one day), stratified by
  dataset and transport type, seed 42: **train 83 / val 15 / test 22 recordings**, each split a mix of
  FCC and Norway. `data/splits.csv` lists every recording and its split.
- Evaluation: one video every 300 s of each val/test recording, no noise, fixed starts.
- Check it yourself: `python scripts/check_leakage.py` and
  `python scripts/crosscheck_pensieve.py --pensieve ../Pensieve-PPO/src`.

## Results (final test: 22 held-out recordings, 84 videos)

| Method | QoE per chunk (95% CI) | Avg quality (kbps) | Freeze s / video | Quality changes / video |
|---|---|---|---|---|
| Near-optimal (knows the future) | 1.203 +/- 0.153 | 1,414 | 0.32 | 2.6 |
| RobustMPC (planner, no learning) | 0.947 +/- 0.202 | 1,373 | 1.47 | 9.2 |
| **DQN (mean of 3 seeds)** | **0.917 +/- 0.177** | 1,327 | 1.14 | 10.3 |
| Rate-based | 0.775 +/- 0.187 | 1,106 | 1.33 | 4.8 |
| Buffer-based (BBA) | 0.640 +/- 0.224 | 1,367 | 2.37 | 24.8 |
| Q-learning (mean of 3 seeds) | 0.580 +/- 0.161 | 1,273 | 1.19 | 20.9 |

Paired per recording (the stricter unit): DQN beats rate-based by **+0.135 +/- 0.052** (better on 19/22
recordings, Wilcoxon p = 4e-5) and is slightly behind RobustMPC (**-0.035 +/- 0.037**, 5/22, p = 0.07,
not significant). The gain over rate-based is higher quality at about the same freeze time; DQN
switches quality about twice as often. Details: `results/test/`, the report, and `notes/viva_prep.md`.

## Demo

```powershell
python scripts\demo.py --pick hard --gif     # results/demo/*.png and .gif
python scripts\demo.py --pick typical
pip install streamlit; streamlit run app.py   # pick any test video in the browser
```

## Units used in results

- **QoE per chunk** = average over the 48 chunks of a video of
  bitrate (Mbps) - 4.3 x freeze time (s) - |bitrate change| (Mbps). Same unit as the Pensieve paper.
- **startup_s**: wait before the first frame (1.52 s for every method on test: with nothing measured
  yet, every player picks the lowest quality for chunk 1). **rebuffer_s / stalls**: freezes after playback started.
- **qoe_ci95**: 95% confidence interval of the mean QoE per chunk.

## Data sources (credit)

- Bandwidth traces: Norway HSDPA 3G logs (Riiser et al., 2013) and FCC Measuring Broadband America (2016),
  as provided in [godka/Pensieve-PPO](https://github.com/godka/Pensieve-PPO) (BSD-2-Clause).
- Video chunk sizes ("EnvivioDash3" video, 6 quality levels, 49 chunks x 4 s): same repository.
- Simulator rules and QoE reward follow (verified with `scripts/crosscheck_pensieve.py`): H. Mao, R. Netravali, M. Alizadeh, *Neural Adaptive Video Streaming with
  Pensieve*, ACM SIGCOMM 2017.

The simulator, the rule-based players, the planners and the tabular Q-learning agent are written from scratch for this
project. The DQN agent uses the implementation in [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
