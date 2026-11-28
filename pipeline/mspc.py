"""Multivariate SPC: a PCA model of normal (passing) wafers, monitored with
Hotelling T² (variation inside the model) and Q / SPE (variation the model
cannot explain), plus per-signal contributions for a flagged wafer.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.pipeline import Pipeline

from pipeline.clean import clean_steps


class PCAMonitor:
    def __init__(self, variance_target=0.70, alpha=0.01, cleaning: dict | None = None):
        self.variance_target = variance_target
        self.alpha = alpha
        self.cleaning = cleaning

    def fit(self, X_ref: pd.DataFrame):
        """X_ref: in-control reference data (passing wafers of the training period)."""
        self.pre_ = Pipeline(clean_steps(self.cleaning)).set_output(transform="pandas")
        Z = self.pre_.fit_transform(X_ref).to_numpy()
        self.features_ = list(self.pre_.get_feature_names_out())
        n = Z.shape[0]
        # Eigen-decomposition of the covariance matrix via SVD.
        _, s, vt = np.linalg.svd(Z, full_matrices=False)
        eig = s ** 2 / (n - 1)
        k = int(np.searchsorted(np.cumsum(eig) / eig.sum(), self.variance_target) + 1)
        self.k_, self.n_ref_ = k, n
        self.P_ = vt[:k].T
        self.lam_ = eig[:k]
        self.explained_ = float(eig[:k].sum() / eig.sum())
        # T² limit (F distribution) and Q limit (Jackson-Mudholkar).
        self.t2_limit_ = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(1 - self.alpha, k, n - k)
        th = [np.sum(eig[k:] ** i) for i in (1, 2, 3)]
        h0 = 1 - 2 * th[0] * th[2] / (3 * th[1] ** 2)
        z = stats.norm.ppf(1 - self.alpha)
        self.q_limit_ = th[0] * (z * np.sqrt(2 * th[1] * h0 ** 2) / th[0] + 1
                                 + th[1] * h0 * (h0 - 1) / th[0] ** 2) ** (1 / h0)
        return self

    def _project(self, X):
        Z = self.pre_.transform(X).to_numpy()
        T = Z @ self.P_
        E = Z - T @ self.P_.T
        return Z, T, E

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        _, T, E = self._project(X)
        t2 = np.sum(T ** 2 / self.lam_, axis=1)
        q = np.sum(E ** 2, axis=1)
        return pd.DataFrame({
            "t2": t2, "q": q,
            "t2_alarm": t2 > self.t2_limit_, "q_alarm": q > self.q_limit_,
        }, index=X.index)

    def contributions(self, x: pd.DataFrame) -> pd.DataFrame:
        """Per-signal contributions for one wafer (a one-row frame)."""
        Z, T, E = self._project(x)
        t2c = ((T / self.lam_) @ self.P_.T * Z)[0]
        qc = (E ** 2)[0]
        return pd.DataFrame({"feature": self.features_, "t2": t2c, "q": qc})

    def info(self) -> dict:
        return {
            "n_components": self.k_, "explained_variance": round(self.explained_, 3),
            "n_reference": self.n_ref_, "n_signals": len(self.features_),
            "t2_limit": float(self.t2_limit_), "q_limit": float(self.q_limit_),
            "alpha": self.alpha,
        }
