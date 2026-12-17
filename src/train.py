"""Model definitions, run-aware cross-validation, tuning and threshold selection."""
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import SEED, MODEL_DIR
from .data_prep import segment_time_splits


def make_models(pos_weight: float = 1.0) -> dict:
    """Baseline first, then three stronger models. Scalers live inside the pipeline
    so they are fitted on training folds only (no leakage)."""
    return {
        "baseline_majority": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=SEED),
        "xgboost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
            n_jobs=-1, random_state=SEED),
    }


def _scores(y, p, thr=0.5):
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
        "f1": f1_score(y, p >= thr, zero_division=0),
    }


def cross_validate_models(models: dict, X, y, groups, n_splits=4) -> pd.DataFrame:
    """Forward-chaining CV over whole runs. Returns mean +/- std per model."""
    folds = list(segment_time_splits(groups, n_splits))
    rows = []
    for name, model in models.items():
        res = []
        for tr, va in folds:
            m = clone(model).fit(X.iloc[tr], y.iloc[tr])
            p = m.predict_proba(X.iloc[va])[:, 1]
            res.append(_scores(y.iloc[va], p))
        r = pd.DataFrame(res)
        rows.append({"model": name,
                     **{f"{k}_mean": r[k].mean() for k in r},
                     **{f"{k}_std": r[k].std() for k in r}})
    return pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)


def tune_xgboost(X, y, groups, n_iter=15, n_splits=4):
    """Small randomised search scored on PR-AUC with run-aware folds."""
    space = {
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.03, 0.05, 0.1],
        "n_estimators": [200, 300, 500],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.8, 1.0],
    }
    base = XGBClassifier(scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
                         eval_metric="logloss", n_jobs=-1, random_state=SEED)
    search = RandomizedSearchCV(base, space, n_iter=n_iter, scoring="average_precision",
                                cv=list(segment_time_splits(groups, n_splits)),
                                random_state=SEED, n_jobs=1)
    search.fit(X, y)
    return search


def best_f1_threshold(y_true, p):
    """Threshold that maximises F1 on the validation set."""
    prec, rec, thr = precision_recall_curve(y_true, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def save_model(model, feature_names, threshold, path=MODEL_DIR / "model.pkl"):
    joblib.dump({"model": model, "features": list(feature_names), "threshold": threshold}, path)
    return path


def load_model(path=MODEL_DIR / "model.pkl"):
    return joblib.load(path)
