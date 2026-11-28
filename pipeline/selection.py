"""Signal selection inside the model pipeline (fitted on training data only, refit per CV fold).

Uses what EDA shows: the pass/fail signal ranking (Mann-Whitney p-value) and the
correlation between signals (to skip redundant ones).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from pipeline.stats import rank_features


def validate_selection(s: dict | None) -> dict:
    """{"top_n": int | None, "max_corr": float | None}; None/absent = option off."""
    s = dict(s or {})
    unknown = set(s) - {"top_n", "max_corr"}
    if unknown:
        raise ValueError(f"unknown selection setting(s): {', '.join(sorted(unknown))}")
    top_n, max_corr = s.get("top_n"), s.get("max_corr")
    if top_n is not None:
        try:
            top_n = int(top_n)
        except (TypeError, ValueError) as e:
            raise ValueError("top N must be a whole number") from e
        if top_n < 1:
            raise ValueError("top N must be at least 1")
    if max_corr is not None:
        try:
            max_corr = float(max_corr)
        except (TypeError, ValueError) as e:
            raise ValueError("max |r| must be a number") from e
        if not 0 < max_corr < 1:
            raise ValueError("max |r| must be between 0 and 1 (exclusive)")
    return {"top_n": top_n, "max_corr": max_corr}


def selection_active(s: dict | None) -> bool:
    s = validate_selection(s)
    return s["top_n"] is not None or s["max_corr"] is not None


class SignalSelector(TransformerMixin, BaseEstimator):
    """Keep the best-ranked signals, skipping redundant ones.

    Signals are ranked by the Mann-Whitney p-value for pass vs fail (as on the EDA page).
    Walking down the ranking, a signal is kept unless its |Pearson r| with an already kept
    signal exceeds ``max_corr``; walking stops once ``top_n`` signals are kept. Either option
    may be None. Signals the test cannot rank (too few values) go to the end.
    After fit, ``keep_`` is the kept list and ``skipped_corr_`` the signals dropped as redundant.
    """

    def __init__(self, top_n=None, max_corr=None):
        self.top_n = top_n
        self.max_corr = max_corr

    def fit(self, X, y):
        X = self._as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        rank = rank_features(X, y)
        ranked = list(rank["feature"]) + [c for c in X.columns if c not in set(rank["feature"])]
        corr = X.corr().abs().fillna(0) if self.max_corr is not None else None
        keep, skipped = [], []
        for c in ranked:
            if self.top_n is not None and len(keep) >= self.top_n:
                break
            if corr is not None and keep and corr.loc[c, keep].max() > self.max_corr:
                skipped.append(c)
                continue
            keep.append(c)
        self.keep_ = keep or ranked[:1]
        self.skipped_corr_ = skipped
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        return self._as_frame(X)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "keep_")
        return np.asarray(self.keep_, dtype=object)

    def _as_frame(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        names = getattr(self, "feature_names_in_", None)
        return pd.DataFrame(X, columns=names)
