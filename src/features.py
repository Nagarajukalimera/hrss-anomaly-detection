"""Feature engineering. Every feature is *causal* (uses only the current and past
rows of the same segment), so it is safe to compute before or after splitting and
works for streaming predictions."""
import numpy as np
import pandas as pd
from .config import TARGET, TIME_COL, SEGMENT_COL, WINDOWS

ACTUATORS = ["BLO", "BHL", "BHR", "BRU", "HR", "HL"]  # as named in the column headers


def sensor_columns(df: pd.DataFrame):
    return [c for c in df.columns if c not in (TARGET, TIME_COL, SEGMENT_COL)]


def build_features(df: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    """Return a feature frame (no target, no segment id)."""
    raw = sensor_columns(df)
    g = df.groupby(SEGMENT_COL, sort=False)
    out = {c: df[c] for c in raw}
    out["time_in_run"] = df[TIME_COL]

    # Cross-sensor features per actuator: power drawn per volt applied
    for a in ACTUATORS:
        out[f"{a}_power_per_volt"] = df[f"O_w_{a}_power"] / (df[f"O_w_{a}_voltage"] + 1.0)
    out["total_power"] = df[[f"O_w_{a}_power" for a in ACTUATORS]].sum(axis=1)
    out["total_voltage"] = df[[f"O_w_{a}_voltage" for a in ACTUATORS]].sum(axis=1)

    # Temporal features inside a run
    for c in raw:
        out[f"{c}_diff1"] = g[c].diff().fillna(0.0)
        for w in windows:
            roll = g[c].rolling(w, min_periods=1)
            out[f"{c}_rmean{w}"] = roll.mean().reset_index(level=0, drop=True)
            out[f"{c}_rstd{w}"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
    feats = pd.DataFrame(out, index=df.index)
    return feats.replace([np.inf, -np.inf], 0.0)
