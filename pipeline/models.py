"""Model zoo. Every model is one scikit-learn Pipeline, cleaning steps included,
so cleaning rules are re-learned inside each training fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

import config
from pipeline.clean import clean_steps
from pipeline.selection import SignalSelector, selection_active, validate_selection


class CappedPCA(PCA):
    """PCA that keeps at most as many components as the data allows, so PCA → LDA
    still trains when only a few signals are selected (or survive cleaning)."""

    def fit_transform(self, X, y=None):
        n = self.n_components
        if isinstance(n, int):
            self.n_components = min(n, *np.shape(X))
        try:
            return super().fit_transform(X, y)
        finally:
            self.n_components = n

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self


class PLSDAClassifier(ClassifierMixin, BaseEstimator):
    """PLS-DA: PLS regression on a 0/1 class indicator; the prediction is the score."""

    def __init__(self, n_components=3):
        self.n_components = n_components

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self.pls_ = PLSRegression(n_components=min(self.n_components, X.shape[1]), scale=False)
        self.pls_.fit(X, (y == self.classes_[-1]).astype(float))
        return self

    def decision_function(self, X):
        check_is_fitted(self, "pls_")
        return self.pls_.predict(np.asarray(X, dtype=float)).ravel()

    def predict(self, X):
        return self.classes_[(self.decision_function(X) >= 0.5).astype(int)]

    def vip(self) -> np.ndarray:
        """Variable Importance in Projection, one value per input signal."""
        t, w, q = self.pls_.x_scores_, self.pls_.x_weights_, self.pls_.y_loadings_
        ss = np.sum(t ** 2, axis=0) * np.sum(q ** 2, axis=0)
        wn = (w / np.linalg.norm(w, axis=0)) ** 2
        return np.sqrt(w.shape[0] * (wn @ ss) / ss.sum())


def _clean_steps(impute=True, scale=True, cleaning: dict | None = None,
                 selection: dict | None = None):
    """Cleaning steps, plus (optionally) signal selection right after the drop-signals filter,
    so ranking and correlation are learned on each training set / CV fold only."""
    steps = clean_steps(cleaning, impute=impute, scale=scale)
    if selection_active(selection):
        s = validate_selection(selection)
        steps.insert(1, ("select", SignalSelector(s["top_n"], s["max_corr"])))
    return steps


def _base_model(key: str, n_pos: int, n_neg: int, cleaning: dict | None = None,
                selection: dict | None = None):
    p = config.MODELS[key]
    rs = config.RANDOM_STATE

    def steps(**kw):
        return _clean_steps(cleaning=cleaning, selection=selection, **kw)

    if key == "dummy":
        return Pipeline([("model", DummyClassifier(strategy="prior"))])
    if key == "logreg_l1":
        return Pipeline(steps() + [("model", LogisticRegression(
            l1_ratio=1.0, solver="liblinear", C=p["C"], class_weight="balanced",
            max_iter=2000, random_state=rs))])
    if key == "pca_lda":
        return Pipeline(steps() + [
            ("pca", CappedPCA(n_components=p["n_components"], random_state=rs)),
            ("model", LinearDiscriminantAnalysis(priors=[0.5, 0.5])),
        ])
    if key == "shrink_lda":
        return Pipeline(steps() + [("model", LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]))])
    if key == "pls_da":
        return Pipeline(steps() + [("model", PLSDAClassifier(p["n_components"]))])
    if key == "random_forest":
        return Pipeline(steps(scale=False) + [("model", RandomForestClassifier(
            n_estimators=p["n_estimators"], min_samples_leaf=p["min_samples_leaf"],
            class_weight="balanced_subsample", n_jobs=-1, random_state=rs))])
    if key == "xgboost":
        # XGBoost handles missing values natively: no imputation, no scaling.
        return Pipeline(steps(impute=False, scale=False) + [("model", XGBClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            learning_rate=p["learning_rate"], subsample=p["subsample"],
            colsample_bytree=p["colsample_bytree"], scale_pos_weight=n_neg / max(n_pos, 1),
            tree_method="hist", eval_metric="aucpr", n_jobs=8, random_state=rs))])
    raise KeyError(f"unknown model {key!r}")


def response_method(key: str) -> str:
    return "decision_function" if key == "pls_da" else "predict_proba"


def build(key: str, y_train, tune_threshold: bool = True, cleaning: dict | None = None,
          selection: dict | None = None):
    """Build an unfitted model. Threshold tuning maximises balanced accuracy
    (= minimises BER) with an inner 5-fold CV on the training data only."""
    y = np.asarray(y_train)
    model = _base_model(key, int((y == 1).sum()), int((y == 0).sum()), cleaning, selection)
    model.set_output(transform="pandas")
    if key == "dummy" or not tune_threshold:
        return model
    return TunedThresholdClassifierCV(
        model, scoring="balanced_accuracy", response_method=response_method(key),
        cv=StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE),
    )


def unwrap(est) -> Pipeline:
    return est.estimator_ if isinstance(est, TunedThresholdClassifierCV) else est


def threshold(est, key: str) -> float:
    if isinstance(est, TunedThresholdClassifierCV):
        return float(est.best_threshold_)
    return 0.0 if response_method(key) == "decision_function" else 0.5


def scores(est, key: str, X) -> np.ndarray:
    """Continuous risk score for the fail class (probability, or PLS score)."""
    if response_method(key) == "decision_function":
        return np.asarray(est.decision_function(X), dtype=float)
    return est.predict_proba(X)[:, 1]


def importance(est, key: str, X_eval: pd.DataFrame) -> pd.DataFrame | None:
    """Per-signal importance in the original signal names.

    logreg: |coef| on standardised signals · LDA: |coef| (PCA-LDA mapped back
    through the loadings) · PLS-DA: VIP · RF: impurity importance ·
    XGBoost: mean |SHAP| (TreeSHAP via pred_contribs) on the evaluation set.
    """
    pipe = unwrap(est)
    model = pipe.named_steps["model"]
    if key == "dummy":
        return None
    pre = pipe[:-1] if key != "pca_lda" else pipe[:-2]
    names = list(pre.get_feature_names_out())
    if key in ("logreg_l1", "shrink_lda"):
        val = np.abs(model.coef_.ravel())
    elif key == "pca_lda":
        val = np.abs(pipe.named_steps["pca"].components_.T @ model.coef_.ravel())
    elif key == "pls_da":
        val = model.vip()
    elif key == "random_forest":
        val = model.feature_importances_
    elif key == "xgboost":
        import xgboost as xgb
        Xt = pre.transform(X_eval)
        contrib = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
        val = np.abs(contrib[:, :-1]).mean(axis=0)
    else:
        return None
    out = pd.DataFrame({"feature": names, "importance": val})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)
