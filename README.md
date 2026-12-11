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
python scripts\explore_data.py
```

## Project layout

| Path | What it holds |
|---|---|
| `src/abr/config.py` | All fixed settings (bitrate ladder, chunk length, reward weights, seed) |
| `src/abr/traces.py` | Loading traces and video sizes |
| `scripts/` | Runnable scripts (data prep, exploration, later training/evaluation) |
| `tests/` | Automatic checks (`python -m pytest -q`) |
| `notes/` | Learning notes and glossary |
| `results/` | Plots and result tables |

## Data sources (credit)

- Bandwidth traces: Norway HSDPA 3G logs (Riiser et al., 2013) and FCC Measuring Broadband America (2016),
  as preprocessed in [godka/Pensieve-PPO](https://github.com/godka/Pensieve-PPO) (BSD-2-Clause).
- Video chunk sizes ("EnvivioDash3" video, 6 quality levels, 49 chunks x 4 s): same repository.
- Setup and QoE reward follow: H. Mao, R. Netravali, M. Alizadeh, *Neural Adaptive Video Streaming with
  Pensieve*, ACM SIGCOMM 2017.

The simulator, baselines and agents in this repository are written from scratch for this project.
