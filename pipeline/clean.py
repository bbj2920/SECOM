"""Data-quality profiling and cleaning transformers.

ColumnFilter and QuantileClipper are scikit-learn transformers, so they sit
inside the model Pipeline and are fitted on training data only (no leakage).
"""
import hashlib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

import config


def validate_settings(s: dict | None) -> dict:
    """Cleaning settings → a complete, checked dict (missing keys take the config defaults)."""
    out = {**config.CLEANING, **(s or {})}
    unknown = set(out) - set(config.CLEANING)
    if unknown:
        raise ValueError(f"unknown cleaning setting(s): {', '.join(sorted(unknown))}")
    try:
        out["max_missing_frac"] = float(out["max_missing_frac"])
        out["min_std"] = float(out["min_std"])
        lo, hi = (float(v) for v in out["clip_quantiles"])
    except (TypeError, ValueError) as e:
        raise ValueError(f"cleaning settings must be numbers: {e}") from e
    if not 0 <= out["max_missing_frac"] <= 1:
        raise ValueError("max missing fraction must be between 0 and 1")
    if out["min_std"] < 0:
        raise ValueError("minimum std must be ≥ 0")
    if not 0 <= lo < hi <= 1:
        raise ValueError("clip quantiles need 0 ≤ lower < upper ≤ 1")
    if out["impute_strategy"] not in ("median", "mean"):
        raise ValueError("impute strategy must be 'median' or 'mean'")
    out["clip_quantiles"] = [lo, hi]
    out["drop_duplicates"] = bool(out["drop_duplicates"])
    out["clip"] = bool(out["clip"])
    return out


def clean_steps(settings: dict | None = None, impute: bool = True, scale: bool = True) -> list:
    """The cleaning steps every model, the EDA views and the PCA monitor share:
    drop signals → impute → clip → scale. Fit them on training data only."""
    c = validate_settings(settings)
    steps = [("filter", ColumnFilter(c["max_missing_frac"], c["min_std"], c["drop_duplicates"]))]
    if impute:
        steps.append(("impute", SimpleImputer(strategy=c["impute_strategy"])))
    if c["clip"]:
        steps.append(("clip", QuantileClipper(*c["clip_quantiles"])))
    if scale:
        steps.append(("scale", StandardScaler()))
    return steps

RULE_ORDER = ["constant", "high_missing", "duplicate"]
RULE_LABELS = {
    "constant": "Constant / near-zero variance",
    "high_missing": "Too many missing values",
    "duplicate": "Duplicate of another signal",
}


def profile(X: pd.DataFrame) -> pd.DataFrame:
    """One row per signal: missingness, spread and range."""
    return pd.DataFrame({
        "missing_frac": X.isna().mean(),
        "n_unique": X.nunique(dropna=True),
        "mean": X.mean(),
        "std": X.std(),
        "min": X.min(),
        "max": X.max(),
    }).rename_axis("feature")


class ColumnFilter(TransformerMixin, BaseEstimator):
    """Drop signals that are constant, mostly missing, or exact duplicates.

    After fit, ``reasons_`` maps every dropped signal to the rule that dropped it.
    """

    def __init__(self, max_missing_frac=0.5, min_std=1e-8, drop_duplicates=True):
        self.max_missing_frac = max_missing_frac
        self.min_std = min_std
        self.drop_duplicates = drop_duplicates

    def fit(self, X, y=None):
        X = self._as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        reasons = {}
        std = X.std()
        for c in X.columns[(X.nunique(dropna=True) <= 1) | (std.fillna(0) <= self.min_std)]:
            reasons[c] = "constant"
        for c in X.columns[X.isna().mean() > self.max_missing_frac]:
            reasons.setdefault(c, "high_missing")
        if self.drop_duplicates:
            rest = [c for c in X.columns if c not in reasons]
            # Identical columns hash identically; NaN positions count as part of the value.
            hashes = pd.Series({
                c: hashlib.sha1(pd.util.hash_pandas_object(X[c], index=False).to_numpy().tobytes()).hexdigest()
                for c in rest
            })
            for c in hashes.index[hashes.duplicated()]:
                reasons[c] = "duplicate"
        self.reasons_ = reasons
        self.keep_ = [c for c in X.columns if c not in reasons]
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        return self._as_frame(X)[self.keep_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "keep_")
        return np.asarray(self.keep_, dtype=object)

    def summary(self) -> dict:
        counts = {r: sum(v == r for v in self.reasons_.values()) for r in RULE_ORDER}
        return {"n_in": self.n_features_in_, "dropped": counts, "n_out": len(self.keep_)}

    def _as_frame(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        names = getattr(self, "feature_names_in_", None)
        return pd.DataFrame(X, columns=names)


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Winsorise every signal to its training-set quantiles; NaN stays NaN."""

    def __init__(self, lower=0.005, upper=0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, "lo_")
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def outlier_counts(X: pd.DataFrame, k: float = 3.0) -> pd.Series:
    """Number of values per signal outside [Q1 - k·IQR, Q3 + k·IQR] (for reporting)."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    return ((X < q1 - k * iqr) | (X > q3 + k * iqr)).sum()
