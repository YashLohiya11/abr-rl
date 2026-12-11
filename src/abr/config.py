"""All fixed settings for the project live here, so every script uses the same values.

The simulator settings match the Pensieve simulator (Mao et al., SIGCOMM 2017; checked line by line
against godka/Pensieve-PPO src/core.py with scripts/crosscheck_pensieve.py).
Fix these BEFORE looking at results - changing them later to make RL look better is cheating.
"""
from pathlib import Path

# ---- Paths ----
ROOT = Path(__file__).resolve().parents[2]          # project root folder
DATA_DIR = ROOT / "data"
TRACE_DIR = DATA_DIR / "traces"                     # contains train/, val/, test/
VIDEO_SIZE_DIR = DATA_DIR / "video_sizes"           # video_size_0 ... video_size_5
RESULTS_DIR = ROOT / "results"

# ---- Video ----
BITRATES_KBPS = [300, 750, 1200, 1850, 2850, 4300]  # the "bitrate ladder" (6 quality levels)
NUM_BITRATES = len(BITRATES_KBPS)
CHUNK_SECONDS = 4.0                                 # each chunk = 4 seconds of video
NUM_CHUNKS = 48                                     # chunks per video = 192 s of video (Pensieve uses 48 of the 49 sizes)
MAX_BUFFER_SECONDS = 60.0                           # player stops downloading when buffer is this full

# ---- Network simulation ----
RTT_SECONDS = 0.08       # fixed delay added to every chunk download (request travels to the server)
DRAIN_STEP_SECONDS = 0.5 # when the buffer is over 60 s the player waits in 0.5 s steps
DELAY_NOISE = (0.9, 1.1) # Pensieve multiplies each download time by a random factor in this range during TRAINING
PAYLOAD_FRACTION = 0.95  # share of the link speed that carries video data (rest = packet headers)
DEFAULT_QUALITY = 1      # quality "before" the first chunk (750 kbps), used for the first smoothness penalty
HISTORY_LEN = 8          # how many past chunks the agent remembers (download speed and time)

# ---- Reward (QoE) ----
REBUFFER_PENALTY = 4.3   # mu: 1 second of freezing costs as much as 4.3 Mbps of quality
SMOOTH_PENALTY = 1.0     # cost per Mbps of quality jump between two chunks

# ---- Data split (by recording, so no recording appears in two splits) ----
TEST_FRACTION = 0.20     # recordings kept aside for the final result
VAL_FRACTION = 0.15      # recordings used for tuning
MIN_MEAN_MBPS = 0.2      # drop recordings whose average speed is below this (lowest quality is 0.3 Mbps)
MIN_DURATION_S = 200     # drop recordings shorter than one video (192 s), so episodes don't loop a short trace
EVAL_START_STEP_S = 300  # val/test: one video starting every 300 s of each recording

# ---- Reproducibility ----
SEED = 42
