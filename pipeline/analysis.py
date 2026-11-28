"""Data-cleaning, EDA and SPC analyses. Each returns plain data plus Plotly figures.

Anything that learns from data (cleaning rules, signal ranking, control
limits, the PCA monitor) uses the training period only; the test period is
only scored.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import config
from pipeline import plots
from pipeline.clean import (RULE_LABELS, ColumnFilter, clean_steps, outlier_counts, profile,
                            validate_settings)
from pipeline.evaluate import time_split
from pipeline.ingest import feature_columns
from pipeline.mspc import PCAMonitor
from pipeline.stats import cluster_order, individuals_limits, rank_features, western_electric
from sklearn.pipeline import Pipeline


def split(df: pd.DataFrame):
    return time_split(df, config.SPLIT["test_frac"])


def summary(df: pd.DataFrame) -> dict:
    train, test = split(df)
    month = df.groupby(df["timestamp"].dt.to_period("M"))["fail"].agg(["size", "sum"])
    return {
        "n_wafers": len(df),
        "n_features": len(feature_columns(df)),
        "n_fail": int(df["fail"].sum()),
        "fail_rate": float(df["fail"].mean()),
        "start": f"{df['timestamp'].min():%Y-%m-%d %H:%M}",
        "end": f"{df['timestamp'].max():%Y-%m-%d %H:%M}",
        "missing_frac": float(df[feature_columns(df)].isna().to_numpy().mean()),
        "split": {
            "train": {"n": len(train), "fails": int(train["fail"].sum()),
                      "end": f"{train['timestamp'].max():%Y-%m-%d %H:%M}"},
            "test": {"n": len(test), "fails": int(test["fail"].sum()),
                     "start": f"{test['timestamp'].min():%Y-%m-%d %H:%M}"},
        },
        "by_month": [{"month": str(k), "n": int(v["size"]), "fails": int(v["sum"])}
                     for k, v in month.iterrows()],
    }


def describe(df: pd.DataFrame) -> list[dict]:
    """Per-signal descriptive statistics (pandas describe + missing % and distinct count).
    Descriptive only: nothing here is used to fit a model."""
    X = df[feature_columns(df)]
    d = X.describe().T
    d["missing_pct"] = X.isna().mean() * 100
    d["n_unique"] = X.nunique()
    d = d.rename(columns={"25%": "q25", "50%": "q50", "75%": "q75"})
    d.index.name = "feature"
    cols = ["count", "missing_pct", "n_unique", "mean", "std", "min", "q25", "q50", "q75", "max"]
    return d[cols].reset_index().to_dict(orient="records")


# ---------- data cleaning (Pre-clean on the Data cleaning page) ----------

def _fit_cleaning(df: pd.DataFrame, feats: list[str], settings: dict):
    """Drop → impute → clip fitted on the training period, applied to every wafer.
    No scaling, so 'after' stays in the signals' own units."""
    train, _ = split(df)
    pre = Pipeline(clean_steps(settings, scale=False)).set_output(transform="pandas")
    pre.fit(train[feats])
    return pre, pre.transform(df[feats]), len(train)


def _clipped_mask(before: pd.DataFrame, pre) -> pd.DataFrame:
    if "clip" not in pre.named_steps:
        return pd.DataFrame(False, index=before.index, columns=before.columns)
    clip = pre.named_steps["clip"]
    return (before < clip.lo_) | (before > clip.hi_)


def _stats(X: pd.DataFrame) -> dict:
    outl = outlier_counts(X)
    return {"signals": X.shape[1],
            "missing_values": int(X.isna().to_numpy().sum()),
            "signals_with_gaps": int(X.isna().any().sum()),
            "constant": int((X.nunique(dropna=True) <= 1).sum()),
            "outlier_values": int(outl.sum()),
            "signals_with_outliers": int((outl > 0).sum())}


def run_cleaning(df: pd.DataFrame, feats: list[str], settings: dict) -> dict:
    """Execute cleaning with these settings and summarise it (stored with the run).
    'before' = the raw selected signals, 'after' = what the models receive (unscaled)."""
    c = validate_settings(settings)
    pre, after, n_train = _fit_cleaning(df, feats, c)
    filt = pre.named_steps["filter"]
    kept_raw = df[filt.keep_]
    clipped = _clipped_mask(kept_raw, pre)
    has_impute = "impute" in pre.named_steps
    per = pd.DataFrame({"clipped": clipped.sum(),
                        "filled": kept_raw.isna().sum() if has_impute else 0})
    top = per[per["clipped"] > 0].sort_values(["clipped", "filled"], ascending=False).head(10)
    return {
        **filt.summary(),
        "dropped_list": [{"feature": f, "rule": r} for f, r in filt.reasons_.items()],
        "n_wafers": len(df), "n_train": n_train,
        "before": _stats(df[feats]),
        "after": _stats(after),
        "imputed": int(kept_raw.isna().to_numpy().sum()) if has_impute else 0,
        "clipped": int(clipped.to_numpy().sum()),
        "signals_clipped": int(clipped.any().sum()),
        "top_clipped": [{"feature": f, "clipped": int(r.clipped), "filled": int(r.filled)}
                        for f, r in top.iterrows()],
    }


def cleaning_compare(df: pd.DataFrame, feats: list[str], settings: dict) -> dict:
    """Before/after figures for a cleaning run (recomputed from its settings)."""
    c = validate_settings(settings)
    pre, _, _ = _fit_cleaning(df, feats, c)
    filt = pre.named_steps["filter"]
    kept_raw = df[filt.keep_]
    changed = (kept_raw.isna() | _clipped_mask(kept_raw, pre)).sum()
    return {
        "waterfall": plots.rule_waterfall(filt.summary(), RULE_LABELS),
        "missing_bar": plots.missing_bar(profile(df[feats]), c["max_missing_frac"]),
        "default_signal": changed.idxmax() if len(changed) and changed.max() > 0
                          else (filt.keep_[0] if filt.keep_ else None),
    }


def cleaned_frame(df: pd.DataFrame, feats: list[str], settings: dict) -> pd.DataFrame:
    """The cleaned dataset to save: same layout as the input file (wafer_id, timestamp,
    label −1/1, signals), kept signals only, gaps filled and extremes clipped with rules
    learned on the training period. Not scaled, so values stay in their own units."""
    _, after, _ = _fit_cleaning(df, feats, validate_settings(settings))
    ids = pd.DataFrame({"wafer_id": df["wafer_id"], "timestamp": df["timestamp"],
                        "label": np.where(df["fail"] == 1, 1, -1)})
    return pd.concat([ids, after], axis=1)


def cleaning_signal(df: pd.DataFrame, feats: list[str], settings: dict, feature: str) -> dict:
    """One signal before vs after: distribution and values over time (or why it was dropped)."""
    pre, after, n_train = _fit_cleaning(df, feats, settings)
    filt = pre.named_steps["filter"]
    raw = df[feature]
    if feature in filt.reasons_:
        why = RULE_LABELS[filt.reasons_[feature]]
        return {"dropped": why,
                "hist": plots.cleaning_signal(raw, None, None, None, feature, dropped=why),
                "trend": plots.cleaning_trend(df, raw, None, None, None, feature, n_train)}
    lo = hi = None
    if "clip" in pre.named_steps:
        i = filt.keep_.index(feature)
        lo, hi = float(pre.named_steps["clip"].lo_[i]), float(pre.named_steps["clip"].hi_[i])
    return {"dropped": None,
            "hist": plots.cleaning_signal(raw, after[feature], lo, hi, feature),
            "trend": plots.cleaning_trend(df, raw, after[feature], lo, hi, feature, n_train)}


def ranking(df: pd.DataFrame, cleaning: dict | None = None) -> pd.DataFrame:
    train, _ = split(df)
    feats = feature_columns(df)
    c = validate_settings(cleaning)
    filt = ColumnFilter(c["max_missing_frac"], c["min_std"], c["drop_duplicates"]).fit(train[feats])
    return rank_features(train[filt.keep_], train["fail"])


def _cleaned(df: pd.DataFrame, cleaning: dict | None = None):
    """Clean + impute + clip + scale, fitted on the training period."""
    train, _ = split(df)
    feats = feature_columns(df)
    pre = Pipeline(clean_steps(cleaning)).set_output(transform="pandas").fit(train[feats])
    return pre.transform(df[feats])


def pca_view(df: pd.DataFrame, cleaning: dict | None = None) -> dict:
    """PCA of the standardised signals, fitted on the training period. Besides the scores it
    reports how much PC1/PC2 explain, how many components 50/70% need, and whether the
    leading components separate fails (AUC) or follow test time (Spearman ρ)."""
    Z = _cleaned(df, cleaning)
    train, _ = split(df)
    n_max = min(len(train), Z.shape[1])
    pca = PCA(n_components=n_max, random_state=config.RANDOM_STATE).fit(Z.iloc[: len(train)])
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    sc = pca.transform(Z)[:, :10]
    t = df["timestamp"].astype("int64").to_numpy()
    y = df["fail"].to_numpy()
    comps = []
    for i in range(min(3, sc.shape[1])):
        auc = roc_auc_score(y, sc[:, i]) if 0 < y.sum() < len(y) else float("nan")
        comps.append({"pc": i + 1, "explained": float(evr[i]),
                      "fail_auc": float(max(auc, 1 - auc)),
                      "time_rho": float(spearmanr(sc[:, i], t)[0])})
    notes = {
        "pc12": float(evr[:2].sum()), "n_signals": int(Z.shape[1]), "n_train": len(train),
        "n_for_50": int(np.searchsorted(cum, 0.5) + 1),
        "n_for_70": int(np.searchsorted(cum, 0.7) + 1),
        "top10": float(cum[min(9, len(cum) - 1)]),
        "components": comps,
    }
    return {"explained": evr[:10].tolist(), "notes": notes,
            "figure": plots.pca_scores(df, sc, evr, cum, comps)}


def correlation(df: pd.DataFrame, rank: pd.DataFrame, top: int = 30) -> dict:
    train, _ = split(df)
    feats = rank["feature"].head(top).tolist()
    order, corr = cluster_order(train[feats])
    return {"order": order, "figure": plots.correlation(corr)}


def spc(df: pd.DataFrame, feature: str) -> dict:
    train, test = split(df)
    lim = individuals_limits(train[feature].to_numpy())
    rules = western_electric(df[feature].to_numpy(), lim["cl"], lim["sigma"])
    te = rules[len(train):]
    return {
        "limits": lim,
        "violations_test": {f"rule_{r}": int((te == r).sum()) for r in (1, 2, 3, 4)},
        "figure": plots.spc_chart(df, feature, lim, rules, boundary=test["timestamp"].iloc[0]),
    }


def mspc(df: pd.DataFrame, cleaning: dict | None = None) -> tuple[PCAMonitor, pd.DataFrame, dict]:
    train, test = split(df)
    feats = feature_columns(df)
    ref = train[train["fail"] == 0]
    mon = PCAMonitor(**config.MSPC, cleaning=cleaning).fit(ref[feats])
    sc = mon.score(df[feats])
    sc = pd.concat([df[["wafer_id", "timestamp", "fail"]], sc], axis=1)
    sc["phase"] = np.where(np.arange(len(df)) < len(train), "train", "test")
    t = sc[sc["phase"] == "test"]
    alarm = t["t2_alarm"] | t["q_alarm"]
    stats = {
        **mon.info(),
        "test_fails_alarmed": int((alarm & (t["fail"] == 1)).sum()),
        "test_fails": int((t["fail"] == 1).sum()),
        "test_passes_alarmed": int((alarm & (t["fail"] == 0)).sum()),
        "test_passes": int((t["fail"] == 0).sum()),
    }
    return mon, sc, stats
