"""Inference helper used by the demo notebook and the Gradio app."""
import pandas as pd
from .data_prep import add_segment_id
from .features import build_features
from .train import load_model
from .config import TARGET, TIME_COL


def predict_frame(raw: pd.DataFrame, bundle=None) -> pd.DataFrame:
    """raw: sensor readings in time order with a Timestamp column (Labels optional).
    Returns the frame with `anomaly_score` and `anomaly_flag` columns."""
    bundle = bundle or load_model()
    df = add_segment_id(raw.reset_index(drop=True))
    X = build_features(df)[bundle["features"]]
    out = df.copy()
    out["anomaly_score"] = bundle["model"].predict_proba(X)[:, 1]
    out["anomaly_flag"] = (out["anomaly_score"] >= bundle["threshold"]).astype(int)
    return out
