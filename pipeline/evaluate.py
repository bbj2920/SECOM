"""Splits and metrics. Accuracy is never reported: 93% of wafers pass, so a
model that always says "pass" is 93% accurate. BER, recall on fails and
PR-AUC are the headline numbers.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit

import config
from pipeline import models


def time_split(df: pd.DataFrame, test_frac: float):
    """Oldest (1 - test_frac) of wafers train, newest test. df must be time-ordered."""
    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("data must be sorted by timestamp")
    cut = int(round(len(df) * (1 - test_frac)))
    return df.iloc[:cut], df.iloc[cut:]


def metrics(y, score, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    both = len(np.unique(y)) == 2
    return {
        "ber": 1 - (recall + spec) / 2,
        "recall_fail": recall,
        "specificity": spec,
        "precision_fail": tp / (tp + fp) if tp + fp else 0.0,
        "roc_auc": roc_auc_score(y, score) if both else float("nan"),
        "pr_auc": average_precision_score(y, score) if both else float("nan"),
        "fail_rate": float(y.mean()),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def cv_splitter(scheme: str):
    if scheme == "time":
        return TimeSeriesSplit(n_splits=config.CV["time"]["n_splits"])
    if scheme == "stratified":
        return StratifiedKFold(config.CV["stratified"]["n_splits"], shuffle=True,
                               random_state=config.RANDOM_STATE)
    raise ValueError(f"unknown CV scheme {scheme!r}")


def cross_validate(key: str, X: pd.DataFrame, y: pd.Series, scheme: str,
                   cleaning: dict | None = None, selection: dict | None = None) -> dict:
    """Refit the whole pipeline (cleaning, signal selection, threshold tuning) in every fold."""
    folds = []
    for tr, te in cv_splitter(scheme).split(X, y):
        est = models.build(key, y.iloc[tr], cleaning=cleaning,
                           selection=selection).fit(X.iloc[tr], y.iloc[tr])
        s = models.scores(est, key, X.iloc[te])
        folds.append(metrics(y.iloc[te], s, est.predict(X.iloc[te])))
    f = pd.DataFrame(folds)
    keys = ["ber", "recall_fail", "specificity", "roc_auc", "pr_auc"]
    return {
        "scheme": scheme,
        "n_folds": len(folds),
        "mean": {k: float(f[k].mean()) for k in keys},
        "std": {k: float(f[k].std()) for k in keys},
        "folds": [{k: float(r[k]) for k in keys} for _, r in f.iterrows()],
    }
