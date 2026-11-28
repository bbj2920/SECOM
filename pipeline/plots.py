"""Plotly figures. Every function returns a go.Figure; the API sends fig.to_json()."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PASS = "#2B6CB0"
FAIL = "#DD7A2B"
GREY = "#8C98A8"
DARK = "#14213D"
LIGHT = "#E7ECF3"
FONT = "IBM Plex Sans, Segoe UI, Arial, sans-serif"


def _style(fig: go.Figure, title: str, height: int = 420, **layout) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.01, "font": {"size": 16, "color": DARK}},
        font={"family": FONT, "size": 13, "color": DARK},
        height=height,
        margin={"l": 64, "r": 24, "t": 60, "b": 52},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1, "xanchor": "right"},
        **layout,
    )
    return fig


# ---------- data quality ----------

def missing_bar(prof: pd.DataFrame, threshold: float) -> go.Figure:
    m = prof["missing_frac"]
    m = m[m > 0].sort_values(ascending=False)
    colors = [FAIL if v > threshold else PASS for v in m]
    fig = go.Figure(go.Bar(x=list(range(len(m))), y=m.values * 100, marker_color=colors,
                           customdata=m.index, hovertemplate="%{customdata}: %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=threshold * 100, line_dash="dash", line_color=DARK,
                  annotation_text=f"drop rule: > {threshold:.0%} missing", annotation_position="top right")
    return _style(fig, f"Missing values per signal ({len(m)} of {len(prof)} signals have gaps)",
                  xaxis_title="Signals, sorted by % missing", yaxis_title="% wafers missing",
                  showlegend=False)


def missing_heatmap(df: pd.DataFrame, features: list[str]) -> go.Figure:
    z = df[features].isna().astype(int).to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z, x=features, y=df["timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
        colorscale=[[0, LIGHT], [1, FAIL]], showscale=False,
        hovertemplate="%{x} at %{y}<extra></extra>"))
    return _style(fig, "Where values are missing (wafers in time order × most-missing signals)",
                  height=480, xaxis={"showticklabels": False, "title": "Signals"},
                  yaxis={"autorange": "reversed", "title": "Wafer (time →)", "showticklabels": False})


def rule_waterfall(summary: dict, labels: dict) -> go.Figure:
    d = summary["dropped"]
    x = ["Raw signals"] + [labels[k] for k in d] + ["Kept for modelling"]
    y = [summary["n_in"]] + [-v for v in d.values()] + [summary["n_out"]]
    fig = go.Figure(go.Waterfall(
        x=x, y=y, measure=["absolute"] + ["relative"] * len(d) + ["total"],
        text=[str(abs(v)) for v in y], textposition="outside",
        increasing={"marker": {"color": PASS}}, decreasing={"marker": {"color": FAIL}},
        totals={"marker": {"color": DARK}}, connector={"line": {"color": GREY}}))
    return _style(fig, "Cleaning rules (learned on the training period)",
                  yaxis_title="Number of signals", showlegend=False)


def fail_rate(df: pd.DataFrame) -> go.Figure:
    w = df.set_index("timestamp")["fail"].resample("W-MON", label="left", closed="left")
    agg = pd.DataFrame({"n": w.size(), "fails": w.sum()})
    agg = agg[agg["n"] > 0]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=agg.index, y=agg["n"] - agg["fails"], name="Pass", marker_color=PASS)
    fig.add_bar(x=agg.index, y=agg["fails"], name="Fail", marker_color=FAIL)
    fig.add_scatter(x=agg.index, y=agg["fails"] / agg["n"] * 100, name="Fail rate %",
                    mode="lines+markers", line={"color": DARK, "width": 2}, secondary_y=True)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Wafers per week", secondary_y=False)
    fig.update_yaxes(title_text="Fail rate (%)", secondary_y=True, showgrid=False, rangemode="tozero")
    return _style(fig, "Weekly volume and fail rate")


# ---------- data cleaning: before / after ----------

AFTER = PASS     # colour for cleaned values
FILLED = FAIL    # colour for imputed values


def cleaning_signal(raw: pd.Series, cleaned: pd.Series | None, lo, hi, feature: str,
                    dropped: str | None = None) -> go.Figure:
    """Histogram of one signal before vs after cleaning, with the clip limits."""
    fig = go.Figure()
    fig.add_histogram(x=raw.dropna(), name="Before (raw)", marker_color=GREY, opacity=0.6, nbinsx=60)
    if dropped:
        return _style(fig, f"{feature}: dropped by the rule '{dropped}'", height=380,
                      xaxis_title=feature, yaxis_title="Wafers", barmode="overlay")
    n_filled = int(raw.isna().sum())
    n_clipped = int(((raw < lo) | (raw > hi)).sum()) if lo is not None else 0
    fig.add_histogram(x=cleaned, name="After cleaning", marker_color=AFTER, opacity=0.55, nbinsx=60)
    for v, txt in ((lo, "clip low"), (hi, "clip high")):
        if v is not None:
            fig.add_vline(x=v, line_dash="dash", line_color=FAIL,
                          annotation_text=txt, annotation_position="top")
    return _style(fig, f"{feature}: distribution<br><sup>{n_filled} filled · {n_clipped} clipped</sup>",
                  height=380, xaxis_title=feature, yaxis_title="Wafers", barmode="overlay")


def cleaning_trend(df: pd.DataFrame, raw: pd.Series, cleaned: pd.Series | None, lo, hi,
                   feature: str, n_train: int) -> go.Figure:
    """One signal over time in a single chart: raw values, where clipped values moved to,
    and the values filled in for gaps. Unchanged values are drawn once (raw)."""
    ts = df["timestamp"]
    fig = go.Figure()
    fig.add_scattergl(x=ts, y=raw, mode="markers", name="Raw value",
                      marker={"color": GREY, "size": 4, "opacity": 0.7})
    sub = f"{int(raw.isna().sum())} missing"
    if cleaned is not None:
        miss = raw.isna()
        moved = ~miss & (cleaned != raw)
        fig.add_scattergl(x=ts[moved], y=cleaned[moved], mode="markers", name="Clipped → limit",
                          marker={"color": AFTER, "size": 6})
        fig.add_scattergl(x=ts[miss], y=cleaned[miss], mode="markers", name="Filled (was missing)",
                          marker={"color": FILLED, "size": 6, "symbol": "diamond"})
        for v in (lo, hi):
            if v is not None:
                fig.add_hline(y=v, line_dash="dash", line_color=FAIL, line_width=1)
        sub = (f"{int(miss.sum())} filled · {int(moved.sum())} clipped"
               + (" · dashed = clip limits (training period)" if lo is not None else ""))
    fig.add_vline(x=ts.iloc[n_train], line_dash="dot", line_color=DARK)
    fig.add_annotation(x=ts.iloc[n_train], y=1, yref="paper", text="test period →", showarrow=False,
                       xanchor="left", yanchor="bottom", font={"size": 12})
    return _style(fig, f"{feature}: over time<br><sup>{sub}</sup>", height=380,
                  xaxis_title="Test time", yaxis_title=feature)


# ---------- inspection (Ingest page: chosen signals) ----------

CLASSES = ((0, "Pass", PASS), (1, "Fail", FAIL))


def inspect_trend(df: pd.DataFrame, feats: list[str], split_at=None, log: bool = False,
                  smooth: bool = False) -> go.Figure:
    """Each signal against test time, one row per signal; optional rolling median and split line."""
    n = len(feats)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.04 if n > 1 else 0,
                        subplot_titles=feats)
    for i, f in enumerate(feats, start=1):
        for lab, name, color in CLASSES:
            d = df[df["fail"] == lab]
            fig.add_scattergl(x=d["timestamp"], y=d[f], mode="markers", name=name,
                              legendgroup=name, showlegend=i == 1,
                              marker={"color": color, "size": 4 if lab == 0 else 6,
                                      "opacity": 0.55 if lab == 0 else 0.9},
                              customdata=d["wafer_id"],
                              hovertemplate="%{customdata}<br>%{x}<br>" + f + " = %{y}<extra></extra>",
                              row=i, col=1)
        if smooth:
            med = df.set_index("timestamp")[f].rolling(50, min_periods=10, center=True).median()
            fig.add_scatter(x=med.index, y=med.values, mode="lines", name="Rolling median (50 wafers)",
                            legendgroup="median", showlegend=i == 1,
                            line={"color": DARK, "width": 2}, row=i, col=1)
        fig.update_yaxes(type="log" if log else "linear", row=i, col=1)
    if split_at is not None:
        fig.add_vline(x=split_at, line_dash="dash", line_color=DARK)
        fig.add_annotation(x=split_at, y=1, yref="paper", text="test period →", showarrow=False,
                           xanchor="left", yanchor="bottom", font={"size": 12})
    return _style(fig, "Signals over time", height=140 + 220 * n)


def inspect_distribution(df: pd.DataFrame, feats: list[str], log: bool = False) -> go.Figure:
    """Pass vs fail distribution of each signal (density-normalised histograms)."""
    n = len(feats)
    fig = make_subplots(rows=n, cols=1, vertical_spacing=0.08 if n > 1 else 0, subplot_titles=feats)
    for i, f in enumerate(feats, start=1):
        for lab, name, color in CLASSES:
            v = df.loc[df["fail"] == lab, f].dropna()
            fig.add_histogram(x=v, name=name, legendgroup=name, showlegend=i == 1,
                              marker_color=color, opacity=0.6, histnorm="probability density",
                              nbinsx=50, row=i, col=1)
        fig.update_xaxes(type="log" if log else "linear", row=i, col=1)
    fig.update_layout(barmode="overlay")
    return _style(fig, "Distribution by test result (density)", height=140 + 220 * n)


def inspect_scatter(df: pd.DataFrame, x: str, y: str, log: bool = False) -> go.Figure:
    fig = go.Figure()
    for lab, name, color in CLASSES:
        d = df[df["fail"] == lab]
        fig.add_scattergl(x=d[x], y=d[y], mode="markers", name=name,
                          marker={"color": color, "size": 5 if lab == 0 else 8,
                                  "opacity": 0.5 if lab == 0 else 0.9},
                          customdata=d["wafer_id"],
                          hovertemplate="%{customdata}<br>" + x + " = %{x}<br>" + y + " = %{y}<extra></extra>")
    axis = "log" if log else "linear"
    return _style(fig, f"{y} vs {x}", height=520, xaxis={"title": x, "type": axis},
                  yaxis={"title": y, "type": axis})


def inspect_matrix(df: pd.DataFrame, feats: list[str]) -> go.Figure:
    fig = go.Figure()
    for lab, name, color in CLASSES:
        d = df[df["fail"] == lab]
        fig.add_trace(go.Splom(
            dimensions=[{"label": f, "values": d[f]} for f in feats], name=name,
            diagonal_visible=False, showupperhalf=False,
            marker={"color": color, "size": 3 if lab == 0 else 5, "opacity": 0.5 if lab == 0 else 0.9}))
    side = 200 * len(feats) + 120
    return _style(fig, "Scatter matrix", height=side)


def inspect_correlation(df: pd.DataFrame, feats: list[str]) -> go.Figure:
    c = df[feats].corr(method="spearman")
    annotate = len(feats) <= 15
    fig = go.Figure(go.Heatmap(
        z=c.values, x=feats, y=feats, zmin=-1, zmax=1, colorscale="RdBu_r",
        text=np.round(c.values, 2) if annotate else None,
        texttemplate="%{text}" if annotate else None,
        hovertemplate="%{y} × %{x}: ρ = %{z:.2f}<extra></extra>",
        colorbar={"title": "ρ"}))
    side = max(420, 28 * len(feats) + 160)
    return _style(fig, "Spearman correlation (pairwise, missing values skipped)", height=side,
                  yaxis={"autorange": "reversed"})


# ---------- EDA / statistics ----------

def distribution(df: pd.DataFrame, feature: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, row_heights=[0.25, 0.75], shared_xaxes=True,
                        vertical_spacing=0.03)
    for lab, name, color in ((0, "Pass", PASS), (1, "Fail", FAIL)):
        v = df.loc[df["fail"] == lab, feature].dropna()
        fig.add_box(x=v, name=name, marker_color=color, boxpoints=False, showlegend=False,
                    row=1, col=1)
        fig.add_histogram(x=v, name=name, marker_color=color, opacity=0.6,
                          histnorm="probability density", nbinsx=50, row=2, col=1)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=feature, row=2, col=1)
    fig.update_yaxes(title_text="Density", row=2, col=1)
    return _style(fig, f"{feature}: pass vs fail distribution")


def volcano(rank: pd.DataFrame, q_cut: float = 0.05, n_label: int = 10) -> go.Figure:
    r = rank.copy()
    r["neglog_q"] = -np.log10(r["q_value"].clip(lower=1e-300))
    sig = r["q_value"] < q_cut
    fig = go.Figure()
    for mask, name, color in ((~sig, f"q ≥ {q_cut}", GREY), (sig, f"q < {q_cut}", FAIL)):
        s = r[mask]
        fig.add_scatter(x=s["auc"] - 0.5, y=s["neglog_q"], mode="markers", name=name,
                        marker={"color": color, "size": 7, "opacity": 0.8}, customdata=s["feature"],
                        hovertemplate="%{customdata}<br>AUC−0.5 = %{x:.3f}<br>−log10 q = %{y:.2f}<extra></extra>")
    top = r.head(n_label)
    fig.add_scatter(x=top["auc"] - 0.5, y=top["neglog_q"], mode="text", text=top["feature"],
                    textposition="top center", showlegend=False, hoverinfo="skip",
                    textfont={"size": 11, "color": DARK})
    fig.add_hline(y=-np.log10(q_cut), line_dash="dash", line_color=GREY)
    return _style(fig, f"Signal screening: Mann-Whitney test, BH-FDR ({int(sig.sum())} signals with q < {q_cut})",
                  xaxis_title="Effect size (AUC − 0.5; > 0 = higher on fails)",
                  yaxis_title="−log10 q-value")


def correlation(corr: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=corr.columns, y=corr.index,
                               zmin=-1, zmax=1, colorscale="RdBu_r",
                               colorbar={"title": "r"},
                               hovertemplate="%{x} × %{y}: r = %{z:.2f}<extra></extra>"))
    # Square: y uses the same scale as x, and both axes shrink to fit (centred in the card).
    return _style(fig, f"Correlation of the top {len(corr)} signals (clustered)", height=640,
                  xaxis={"constrain": "domain"},
                  yaxis={"autorange": "reversed", "scaleanchor": "x", "scaleratio": 1,
                         "constrain": "domain"})


def pca_scores(df: pd.DataFrame, scores: np.ndarray, evr: np.ndarray, cum: np.ndarray,
               comps: list[dict]) -> go.Figure:
    """Left: PC1 vs PC2, coloured by test date, fails ringed in orange. Right: cumulative
    variance explained, so the share PC1+PC2 cover is seen in context."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.14,
                        subplot_titles=("Scores (colour = test date)", "Cumulative variance explained"))
    ts = df["timestamp"]
    days = (ts - ts.min()).dt.total_seconds().to_numpy() / 86400
    months = [m for m in pd.date_range(ts.min(), ts.max(), freq="MS")]   # month starts after start
    ticks = [ts.min()] + months
    tickvals = [(m - ts.min()).total_seconds() / 86400 for m in ticks]
    ticktext = [ts.min().strftime("%b %d")] + [m.strftime("%b") for m in months]
    ids = df["wafer_id"].to_numpy()
    when = ts.dt.strftime("%Y-%m-%d").to_numpy()
    fail = df["fail"].to_numpy() == 1
    for mask, name, ring, size in ((~fail, "Pass", "white", 6), (fail, "Fail (orange ring)", FAIL, 10)):
        fig.add_scatter(
            x=scores[mask, 0], y=scores[mask, 1], mode="markers", name=name,
            marker={"color": days[mask], "colorscale": "Viridis", "cmin": 0, "cmax": days.max(),
                    "size": size, "opacity": 0.85 if name == "Pass" else 1,
                    "line": {"width": 0.5 if name == "Pass" else 2.2, "color": ring},
                    "showscale": name == "Pass",
                    # vertical bar in the gap between the panels, clear of every axis title
                    "colorbar": {"title": {"text": "Test date", "side": "top"},
                                 "tickvals": tickvals, "ticktext": ticktext,
                                 "x": 0.60, "xanchor": "left", "y": 0.5, "len": 0.85,
                                 "thickness": 12}},
            customdata=np.column_stack([ids[mask], when[mask]]),
            hovertemplate="%{customdata[0]} · %{customdata[1]}<extra>" + name.split(" ")[0] + "</extra>",
            row=1, col=1)
    n70 = int(np.searchsorted(cum, 0.7) + 1)
    k = np.arange(1, min(len(cum), max(30, n70 + 10)) + 1)        # show a bit past 70%
    fig.add_scatter(x=k, y=cum[: len(k)] * 100, mode="lines+markers", name="Cumulative %",
                    marker={"size": 4, "color": DARK}, line={"color": DARK}, showlegend=False,
                    hovertemplate="PC1–PC%{x}: %{y:.1f}%<extra></extra>", row=1, col=2)
    for level in (50, 70):
        fig.add_hline(y=level, line_dash="dot", line_color=GREY, row=1, col=2,
                      annotation_text=f"{level}%", annotation_position="bottom right")
    fig.add_scatter(x=[2], y=[cum[1] * 100], mode="markers+text", text=[f" PC1+PC2: {cum[1]:.1%}"],
                    textposition="middle right", marker={"size": 10, "color": FAIL},
                    showlegend=False, hoverinfo="skip", row=1, col=2)
    fig.update_xaxes(title_text=f"PC1 ({evr[0]:.1%} of variation)", row=1, col=1)
    fig.update_yaxes(title_text=f"PC2 ({evr[1]:.1%} of variation)", row=1, col=1)
    fig.update_xaxes(title_text="Number of components", row=1, col=2)
    fig.update_yaxes(title_text="% of variation", range=[0, 100], row=1, col=2)
    lead = comps[0]
    if abs(lead["time_rho"]) >= 0.3:
        title = (f"PC1 follows test time (ρ = {lead['time_rho']:+.2f}), "
                 f"not pass/fail (AUC {lead['fail_auc']:.2f})")
    elif lead["fail_auc"] >= 0.65:
        title = f"PC1 separates failing wafers (AUC {lead['fail_auc']:.2f})"
    else:
        title = "No strong time or pass/fail pattern in the leading components"
    _style(fig, title, height=500)
    # legend top-left above the scores panel, so it does not run into the right panel's title
    fig.update_layout(legend={"orientation": "h", "x": 0, "xanchor": "left", "y": 1.0, "yanchor": "bottom"})
    return fig


def spc_chart(df: pd.DataFrame, feature: str, lim: dict, rules: np.ndarray,
              boundary=None) -> go.Figure:
    t, x = df["timestamp"], df[feature]
    fig = go.Figure()
    fig.add_scatter(x=t, y=x, mode="lines+markers", name=feature,
                    line={"color": GREY, "width": 1}, marker={"color": PASS, "size": 4},
                    customdata=df["wafer_id"], hovertemplate="%{customdata}<br>%{y:.4g}<extra></extra>")
    v = rules > 0
    fig.add_scatter(x=t[v], y=x[v], mode="markers", name="Western Electric violation",
                    marker={"color": FAIL, "size": 9, "symbol": "diamond"},
                    customdata=np.stack([df["wafer_id"][v], rules[v]], axis=1),
                    hovertemplate="%{customdata[0]}: rule %{customdata[1]}<extra></extra>")
    f = df["fail"] == 1
    fig.add_scatter(x=t[f], y=x[f], mode="markers", name="Failed wafer",
                    marker={"color": DARK, "size": 8, "symbol": "x-thin", "line": {"width": 2, "color": DARK}},
                    hoverinfo="skip")
    for key, dash, name in (("ucl", "dash", "UCL"), ("cl", "solid", "CL"), ("lcl", "dash", "LCL")):
        fig.add_hline(y=lim[key], line_dash=dash, line_color=DARK, line_width=1,
                      annotation_text=name, annotation_position="right")
    if boundary is not None:
        fig.add_vline(x=boundary, line_dash="dot", line_color=GREY)
        fig.add_annotation(x=boundary, y=1, yref="paper", text="limits from ← | monitoring →",
                           showarrow=False, yanchor="bottom", font={"size": 11, "color": GREY})
    return _style(fig, f"Individuals control chart: {feature} (σ from moving range)", height=440,
                  yaxis_title=feature)


def mspc_chart(sc: pd.DataFrame, info: dict, boundary) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Hotelling T² (inside the PCA model)",
                                        "Q / SPE (outside the PCA model)"))
    for row, col, lim in ((1, "t2", info["t2_limit"]), (2, "q", info["q_limit"])):
        for lab, name, color, size in ((0, "Pass", PASS, 4), (1, "Fail", FAIL, 7)):
            m = sc["fail"] == lab
            fig.add_scatter(x=sc.loc[m, "timestamp"], y=sc.loc[m, col], mode="markers", name=name,
                            marker={"color": color, "size": size}, showlegend=row == 1,
                            customdata=sc.loc[m, "wafer_id"],
                            hovertemplate="%{customdata}<br>%{y:.3g}<extra></extra>", row=row, col=1)
        fig.add_hline(y=lim, line_dash="dash", line_color=DARK, row=row, col=1)
        # Annotations on a log axis take log10(y); add_hline's own label would sit at 10^lim
        # and stretch the autorange to ~1e100.
        fig.add_annotation(x=0, xref=f"x{'' if row == 1 else row} domain", y=np.log10(lim),
                           yref=f"y{'' if row == 1 else row}", text=f"{1 - info['alpha']:.0%} limit",
                           showarrow=False, xanchor="left", yanchor="bottom")
        fig.update_yaxes(type="log", row=row, col=1)
        fig.add_vline(x=boundary, line_dash="dot", line_color=GREY, row=row, col=1)
    return _style(fig, f"Multivariate SPC: PCA on passing training wafers "
                       f"({info['n_components']} PCs, {info['explained_variance']:.0%} variance)",
                  height=620)


def contribution_bar(contrib: pd.DataFrame, stat: str, wafer_id: str, top: int = 15) -> go.Figure:
    c = contrib.reindex(contrib[stat].abs().sort_values(ascending=False).index).head(top)[::-1]
    fig = go.Figure(go.Bar(x=c[stat], y=c["feature"], orientation="h",
                           marker_color=[FAIL if v > 0 else PASS for v in c[stat]]))
    return _style(fig, f"{wafer_id}: top {top} contributions to {'T²' if stat == 't2' else 'Q'}",
                  height=460, xaxis_title="Contribution", showlegend=False)


# ---------- models ----------

def confusion(m: dict, label: str) -> go.Figure:
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    text = [[f"{m['tn']}<br>pass → pass", f"{m['fp']}<br>false alarm"],
            [f"{m['fn']}<br>missed fail", f"{m['tp']}<br>fail caught"]]
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted pass", "Predicted fail"],
                               y=["Actual pass", "Actual fail"], text=text, texttemplate="%{text}",
                               colorscale=[[0, LIGHT], [1, PASS]], showscale=False,
                               textfont={"size": 15}))
    return _style(fig, f"{label}: confusion matrix (test period)", height=380,
                  yaxis={"autorange": "reversed"})


def importance_bar(imp: pd.DataFrame, label: str, what: str, top: int = 20) -> go.Figure:
    s = imp.head(top)[::-1]
    fig = go.Figure(go.Bar(x=s["importance"], y=s["feature"], orientation="h", marker_color=PASS))
    return _style(fig, f"{label}: top {top} signals ({what})", height=520,
                  xaxis_title=what, showlegend=False)


def risk_timeline(test: pd.DataFrame, score, thr: float, label: str) -> go.Figure:
    fig = go.Figure()
    for lab, name, color, size in ((0, "Pass", PASS, 5), (1, "Fail", FAIL, 9)):
        m = (test["fail"] == lab).to_numpy()
        fig.add_scatter(x=test["timestamp"][m], y=np.asarray(score)[m], mode="markers", name=name,
                        marker={"color": color, "size": size, "opacity": 0.8},
                        customdata=test["wafer_id"][m], hovertemplate="%{customdata}<br>%{y:.3f}<extra></extra>")
    fig.add_hline(y=thr, line_dash="dash", line_color=DARK,
                  annotation_text=f"alarm threshold {thr:.3g}", annotation_position="top left")
    return _style(fig, f"{label}: risk score over the test period", yaxis_title="Fail score")


def model_comparison(rows: pd.DataFrame) -> go.Figure:
    x = rows["label"].str.replace(" · ", "<br>", regex=False)     # model / time / selection on lines
    # No chart or panel titles (removed on request); the page explains both panels under the table.
    fig = make_subplots(rows=1, cols=2)
    fig.add_bar(x=x, y=rows["ber"] * 100, marker_color=DARK, name="BER (test) %",
                text=(rows["ber"] * 100).round(1), textposition="outside", row=1, col=1)
    fig.add_bar(x=x, y=rows["roc_auc"], marker_color=PASS, name="ROC-AUC", row=1, col=2)
    fig.add_bar(x=x, y=rows["pr_auc"], marker_color=FAIL, name="PR-AUC", row=1, col=2)
    fig.update_yaxes(title_text="BER on the test period (%)", range=[0, 60], row=1, col=1)
    fig.update_yaxes(title_text="ROC-AUC / PR-AUC (test period)", range=[0, 1], row=1, col=2)
    fig.update_layout(barmode="group")
    _style(fig, "", height=480)
    fig.update_layout(margin={"t": 40})       # room for the legend only
    return fig
