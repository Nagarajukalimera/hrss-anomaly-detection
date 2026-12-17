"""Metrics, plots and error analysis."""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, precision_score,
                             recall_score, matthews_corrcoef, confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_curve)
from sklearn.inspection import permutation_importance
from .config import FIG_DIR, SEED, SEGMENT_COL, TARGET


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"threshold": thr, "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "mcc": matthews_corrcoef(y, pred), "pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p)}


def plot_confusion(y, p, thr, title, fname):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y, p >= thr), display_labels=["normal", "anomaly"]).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title); fig.tight_layout(); fig.savefig(FIG_DIR / fname, dpi=150); return fig


def plot_pr_curves(curves: dict, fname):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for label, (y, p) in curves.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=f"{label} (AP={average_precision_score(y, p):.2f})")
        ax.axhline(y.mean(), ls=":", color="grey", lw=0.8)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=8)
    ax.set_title("Precision-recall (dotted = prevalence)"); fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150); return fig


def importance_table(model, X, y, n_repeats=5, scoring="average_precision"):
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=SEED, n_jobs=1)
    return (pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def plot_importance(tbl, fname, top=15):
    t = tbl.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(t.feature, t.importance, xerr=t["std"]); ax.set_xlabel("Drop in PR-AUC when shuffled")
    ax.set_title("Permutation importance (test set)"); fig.tight_layout()
    fig.savefig(FIG_DIR / fname, dpi=150); return fig


def error_analysis(df_split: pd.DataFrame, p, thr):
    """Add predictions and summarise where the model fails."""
    d = df_split[[SEGMENT_COL, TARGET, "Timestamp"]].copy()
    d["p"] = p; d["pred"] = (p >= thr).astype(int)
    d["fn"] = (d[TARGET] == 1) & (d.pred == 0)
    d["fp"] = (d[TARGET] == 0) & (d.pred == 1)
    # length of the anomaly burst each row belongs to
    burst = (d[TARGET] != d[TARGET].shift()).cumsum()
    d["burst_len"] = d.groupby(burst)[TARGET].transform("size")
    d["pos_in_run"] = d.groupby(SEGMENT_COL).cumcount() / d.groupby(SEGMENT_COL)[TARGET].transform("size")
    return d


def recall_by_burst_length(d: pd.DataFrame):
    a = d[d[TARGET] == 1].copy()
    a["burst_bin"] = pd.cut(a.burst_len, [0, 10, 30, 100, 1000], labels=["<=10", "11-30", "31-100", ">100"])
    return a.groupby("burst_bin", observed=True).agg(rows=(TARGET, "size"), recall=("pred", "mean")).round(3)
