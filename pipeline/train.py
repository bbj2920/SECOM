"""Train one model on the time-ordered split, evaluate, and register the run."""
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

import config
from pipeline import evaluate, models, plots
from pipeline.clean import validate_settings
from pipeline.selection import validate_selection
from pipeline.ingest import feature_columns

IMPORTANCE_KIND = {
    "logreg_l1": "|coefficient|",
    "pca_lda": "|LDA weight via PCA loadings|",
    "shrink_lda": "|LDA coefficient|",
    "pls_da": "VIP score",
    "random_forest": "impurity importance",
    "xgboost": "mean |SHAP|",
}


def run_experiment(conn: sqlite3.Connection, df: pd.DataFrame, key: str, data_hash: str,
                   cv_schemes: tuple[str, ...] = (), features: list[str] | None = None,
                   cleaning: dict | None = None, cleaning_run: int | None = None,
                   selection: dict | None = None) -> dict:
    """features: the signals to train on (the saved feature selection); None = all.
    cleaning: the cleaning settings (from the latest cleaning run); None = config defaults.
    selection: in-pipeline signal selection {"top_n", "max_corr"} (see pipeline.selection)."""
    cleaning = validate_settings(cleaning)
    selection = validate_selection(selection)
    label = config.MODELS[key]["label"]
    all_feats = feature_columns(df)
    feats = all_feats if features is None else [f for f in all_feats if f in set(features)]
    if not feats:
        raise ValueError("no signals selected for training")
    train, test = evaluate.time_split(df, config.SPLIT["test_frac"])
    Xtr, ytr, Xte, yte = train[feats], train["fail"], test[feats], test["fail"]

    t0 = time.perf_counter()
    est = models.build(key, ytr, cleaning=cleaning, selection=selection).fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0

    score = models.scores(est, key, Xte)
    pred = est.predict(Xte)
    thr = models.threshold(est, key)
    m = evaluate.metrics(yte, score, pred)
    cv = {s: evaluate.cross_validate(key, df[feats], df["fail"], s, cleaning, selection)
          for s in cv_schemes}
    imp = models.importance(est, key, Xte)

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{key}-{uuid.uuid4().hex[:4]}"
    out_dir = config.ARTIFACT_DIR / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": est, "key": key, "features": feats, "threshold": thr}, out_dir / "model.joblib")
    if imp is not None:
        imp.to_csv(out_dir / "importance.csv", index=False)

    figs = {
        "confusion": plots.confusion(m, label),
        "risk": plots.risk_timeline(test, score, thr, label),
    }
    if imp is not None:
        figs["importance"] = plots.importance_bar(imp, label, IMPORTANCE_KIND[key])
    (out_dir / "figures.json").write_text(
        json.dumps({k: json.loads(f.to_json()) for k, f in figs.items()}))

    params = {k: v for k, v in config.MODELS[key].items() if k != "label"}
    params.update({"cleaning": cleaning, "cleaning_run": cleaning_run, "split": config.SPLIT,
                   "threshold_tuning": key != "dummy",
                   "signals": {"n_selected": len(feats), "n_available": len(all_feats),
                               "n_model": _signals_into_model(est),
                               "selected": "all" if len(feats) == len(all_feats) else feats},
                   "selection": {**selection, **_selected_by_model(est)}})
    conn.execute(
        "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), key,
         json.dumps(params, default=str), data_hash, "time_ordered_holdout",
         len(train), len(test), thr, json.dumps(m), json.dumps(cv) if cv else None,
         round(fit_s, 2), _rel(out_dir)),
    )
    conn.executemany(
        "INSERT INTO predictions VALUES (?,?,?,?,?)",
        [(run_id, w, float(s), int(p), int(f))
         for w, s, p, f in zip(test["wafer_id"], score, pred, yte)],
    )
    conn.commit()
    return {"run_id": run_id, "model": key, "label": label, "threshold": thr,
            "metrics": m, "cv_metrics": cv or None, "fit_seconds": round(fit_s, 2),
            "n_signals": params["signals"]["n_model"], "selection": params["selection"],
            "top_signals": imp.head(10).to_dict(orient="records") if imp is not None else []}


def _selected_by_model(est) -> dict:
    """Signals the fitted model's SignalSelector kept (empty if selection was off)."""
    pipe = models.unwrap(est)
    if "select" not in pipe.named_steps:
        return {}
    sel = pipe.named_steps["select"]
    return {"n_used": len(sel.keep_), "used": sel.keep_, "n_skipped_corr": len(sel.skipped_corr_)}


def _signals_into_model(est) -> int | None:
    """Signals that reach the model: after the Ingest selection, the cleaning filter and
    the in-model SignalSelector (None for the dummy, which has no cleaning steps)."""
    steps = models.unwrap(est).named_steps
    for name in ("select", "filter"):
        if name in steps:
            return len(steps[name].keep_)
    return None


def _rel(p: Path) -> str:
    """Store artifact paths relative to the project so the folder can be moved."""
    try:
        return str(p.relative_to(config.BASE_DIR))
    except ValueError:
        return str(p)


def load_figures(run: dict) -> dict:
    return json.loads((config.BASE_DIR / run["artifact_dir"] / "figures.json").read_text())


def load_model(run: dict) -> dict:
    return joblib.load(config.BASE_DIR / run["artifact_dir"] / "model.joblib")
