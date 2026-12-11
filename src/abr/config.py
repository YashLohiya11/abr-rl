"""All fixed settings for the project live here, so every script uses the same values.

Values follow the Pensieve setup (Mao et al., SIGCOMM 2017) so results are comparable.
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
NUM_CHUNKS = 49                                     # chunks per video (about 3 minutes 16 seconds)
MAX_BUFFER_SECONDS = 60.0                           # player stops downloading when buffer is this full

# ---- Network simulation ----
RTT_SECONDS = 0.08       # fixed delay before each chunk download starts (request travels to server)
PAYLOAD_FRACTION = 0.95  # share of the link speed that carries video data (rest = packet headers)
DEFAULT_QUALITY = 1      # quality "before" the first chunk (750 kbps), used for the first smoothness penalty
HISTORY_LEN = 8          # how many past chunks the agent remembers (download speed and time)

# ---- Reward (QoE) ----
REBUFFER_PENALTY = 4.3   # mu: 1 second of freezing costs as much as 4.3 Mbps of quality
SMOOTH_PENALTY = 1.0     # cost per Mbps of quality jump between two chunks

# ---- Data split ----
VAL_FRACTION = 0.2       # 20% of the training traces are kept aside for tuning
MIN_MEAN_MBPS = 0.2      # drop traces whose average speed is below this (the lowest quality is 0.3 Mbps)

# ---- Reproducibility ----
SEED = 42
