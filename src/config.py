"""Central configuration so every notebook and script uses the same settings."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "HRSS_anomalous_optimized.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

TARGET = "Labels"          # 0 = normal, 1 = anomaly
TIME_COL = "Timestamp"     # seconds since the start of each run
SEGMENT_COL = "segment_id" # added by data_prep.add_segment_id

# Chronological split, aligned to run boundaries (see data_prep.chronological_split)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15            # test = remaining 0.15

# Rolling-window sizes (in rows) used for engineered features
WINDOWS = (5, 20)

# Source of the dataset. Fill in the direct URL you downloaded it from.
DATA_URL = ""  # e.g. "https://.../HRSS_anomalous_optimized.csv"

for _d in (PROCESSED_DIR, MODEL_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
