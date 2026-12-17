"""Loading, cleaning and splitting.

Key fact found during EDA: `Timestamp` is NOT globally increasing. It resets to ~0
110 times, so the file is a concatenation of 111 separate runs of the storage system.
We call each run a *segment*. Anything time-based (rolling windows, splits, CV) must
respect segment boundaries.
"""
import pandas as pd
from .config import RAW_PATH, TARGET, TIME_COL, SEGMENT_COL, TRAIN_FRAC, VAL_FRAC


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def add_segment_id(df: pd.DataFrame) -> pd.DataFrame:
    """A new segment starts every time the timestamp goes backwards."""
    df = df.copy()
    df[SEGMENT_COL] = (df[TIME_COL].diff() < 0).cumsum().astype(int)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, type-fix and annotate the raw frame. Row order is preserved
    because it is the only record of chronology."""
    df = df.reset_index(drop=True)
    assert df.isna().sum().sum() == 0, "unexpected missing values"
    df[TARGET] = df[TARGET].astype(int)
    assert set(df[TARGET].unique()) <= {0, 1}
    return add_segment_id(df)


def chronological_split(df: pd.DataFrame, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """Split train/val/test in time order, cutting only at segment boundaries so a
    single run never straddles two sets."""
    seg_sizes = df.groupby(SEGMENT_COL, sort=True).size()
    cum = seg_sizes.cumsum() / len(df)
    train_segs = cum.index[cum <= train_frac]
    val_segs = cum.index[(cum > train_frac) & (cum <= train_frac + val_frac)]
    test_segs = cum.index[cum > train_frac + val_frac]
    pick = lambda segs: df[df[SEGMENT_COL].isin(segs)].reset_index(drop=True)
    return pick(train_segs), pick(val_segs), pick(test_segs)


def segment_time_splits(groups, n_splits=4):
    """Expanding-window CV over whole segments (forward chaining).
    Fold i trains on chunks 0..i and validates on chunk i+1. Yields index arrays,
    so it can be passed straight to sklearn as `cv=list(...)`."""
    import numpy as np
    groups = np.asarray(groups)
    uniq = pd.unique(groups)  # in order of appearance
    chunks = np.array_split(uniq, n_splits + 1)
    for i in range(n_splits):
        tr = np.isin(groups, np.concatenate(chunks[: i + 1]))
        va = np.isin(groups, chunks[i + 1])
        yield np.where(tr)[0], np.where(va)[0]
