# Reinforcement Learning-Based Adaptive Bitrate Selection for Video Streaming Using Real Network Traces

Course project, BCSE432E Reinforcement Learning (VIT, Winter 2026-27).

An agent learns to choose the quality (bitrate) of each video chunk so that the video looks sharp,
doesn't freeze and doesn't keep changing quality. It is trained and tested in a simulator that replays
real recordings of internet speed. It is compared against simple rule-based players and against the
best possible score (a planner that knows the future).

## Setup (Windows, PowerShell)

```powershell
# 1. Create and activate a virtual environment (Python 3.11-3.13)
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
| `src/abr/players.py` | Rule-based players: fixed, random, rate-based, buffer-based (BBA) |
| `src/abr/evaluate.py` | One evaluation harness used for every method (same videos, same metrics) |
| `scripts/prepare_data.py` | Builds `data/` and the train/val/test split (by session, stratified) |
| `scripts/crosscheck_pensieve.py` | Proves the simulator matches the Pensieve reference simulator chunk by chunk |
| `scripts/check_leakage.py` | Proves no test recording is a copy of a training recording |
| `scripts/evaluate_baselines.py` | Scores the rule-based players on validation |
| `tests/` | Automatic checks (`python -m pytest -q`) |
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

## Units used in results

- **QoE per chunk** = average over the 48 chunks of a video of
  bitrate (Mbps) - 4.3 x freeze time (s) - |bitrate change| (Mbps). Same unit as the Pensieve paper.
- **startup_s**: wait before the first frame. **rebuffer_s / stalls**: freezes after playback started.
- **qoe_ci95**: 95% confidence interval of the mean QoE per chunk.

## Data sources (credit)

- Bandwidth traces: Norway HSDPA 3G logs (Riiser et al., 2013) and FCC Measuring Broadband America (2016),
  as provided in [godka/Pensieve-PPO](https://github.com/godka/Pensieve-PPO) (BSD-2-Clause).
- Video chunk sizes ("EnvivioDash3" video, 6 quality levels, 49 chunks x 4 s): same repository.
- Simulator rules and QoE reward follow (verified with `scripts/crosscheck_pensieve.py`): H. Mao, R. Netravali, M. Alizadeh, *Neural Adaptive Video Streaming with
  Pensieve*, ACM SIGCOMM 2017.

The simulator, baselines and agents in this repository are written from scratch for this project.
