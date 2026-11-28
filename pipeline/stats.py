"""Statistics: per-signal pass/fail tests, SPC limits and Western Electric rules."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform


def rank_features(X: pd.DataFrame, y: pd.Series, min_per_class: int = 5) -> pd.DataFrame:
    """Mann-Whitney U test per signal, Benjamini-Hochberg q-values, AUC effect size.

    auc > 0.5 means the signal tends to be higher on failing wafers.
    """
    y = np.asarray(y)
    rows = []
    for c in X.columns:
        v = X[c].to_numpy()
        ok = ~np.isnan(v)
        a, b = v[ok & (y == 1)], v[ok & (y == 0)]
        if len(a) < min_per_class or len(b) < min_per_class or np.nanstd(v) == 0:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append({
            "feature": c,
            "auc": u / (len(a) * len(b)),
            "p_value": p,
            "cohens_d": (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0,
            "mean_fail": a.mean(),
            "mean_pass": b.mean(),
            "n_fail": len(a),
            "n_pass": len(b),
        })
    out = pd.DataFrame(rows)
    out["q_value"] = stats.false_discovery_control(out["p_value"].to_numpy())
    out["effect"] = (out["auc"] - 0.5).abs()
    return out.sort_values(["p_value", "effect"], ascending=[True, False]).reset_index(drop=True)


def cluster_order(X: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    """Order signals by hierarchical clustering on 1 - |r| so correlated blocks sit together."""
    corr = X.corr().fillna(0)
    dist = (1 - corr.abs()).clip(lower=0).to_numpy(copy=True)   # writable (pandas 3 copy-on-write)
    np.fill_diagonal(dist, 0)
    link = hierarchy.linkage(squareform(dist, checks=False), method="average")
    order = [corr.columns[i] for i in hierarchy.leaves_list(link)]
    return order, corr.loc[order, order]


def individuals_limits(x: np.ndarray) -> dict:
    """I-chart limits from the moving range: sigma = MR̄ / d2, d2 = 1.128."""
    x = x[~np.isnan(x)]
    mr = np.abs(np.diff(x))
    sigma = mr.mean() / 1.128
    cl = x.mean()
    return {"cl": cl, "sigma": sigma, "ucl": cl + 3 * sigma, "lcl": cl - 3 * sigma}


def western_electric(x: np.ndarray, cl: float, sigma: float) -> np.ndarray:
    """Return, per point, the first Western Electric rule it violates (0 = none).

    1: one point beyond 3σ
    2: 2 of 3 consecutive points beyond 2σ on the same side
    3: 4 of 5 consecutive points beyond 1σ on the same side
    4: 8 consecutive points on the same side of the centre line
    NaN points are skipped (rules run on the observed sequence).
    """
    out = np.zeros(len(x), dtype=int)
    idx = np.flatnonzero(~np.isnan(x))
    if sigma <= 0 or len(idx) == 0:
        return out
    z = (x[idx] - cl) / sigma
    n = len(z)
    rule = np.zeros(n, dtype=int)

    def flag(i, r):
        if rule[i] == 0:
            rule[i] = r

    for i in range(n):
        if abs(z[i]) > 3:
            flag(i, 1)
        for side in (1, -1):
            w3 = z[max(0, i - 2): i + 1] * side
            if len(w3) == 3 and (w3 > 2).sum() >= 2 and z[i] * side > 2:
                flag(i, 2)
            w5 = z[max(0, i - 4): i + 1] * side
            if len(w5) == 5 and (w5 > 1).sum() >= 4 and z[i] * side > 1:
                flag(i, 3)
            w8 = z[max(0, i - 7): i + 1] * side
            if len(w8) == 8 and (w8 > 0).all():
                flag(i, 4)
    out[idx] = rule
    return out
