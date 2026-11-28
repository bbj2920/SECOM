"""JSON API. Figures are returned as Plotly JSON ({data, layout})."""
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from flask import Blueprint, Response, jsonify, request
from werkzeug.utils import secure_filename

import config
from app import services as S
from pipeline import analysis, db, ingest, models, plots, train
from pipeline.clean import RULE_LABELS, validate_settings
from pipeline.ingest import feature_columns
from pipeline.selection import validate_selection

bp = Blueprint("api", __name__, url_prefix="/api")


def ok(payload):
    return jsonify(S.clean_json(payload))


def _feature_arg(df, default=None):
    f = request.args.get("feature") or default
    if f not in feature_columns(df):
        raise S.BadRequest(f"unknown feature {f!r}")
    return f


def _cleaning_run():
    """Latest cleaning run for the saved data (None = cleaning not run yet)."""
    return db.latest_cleaning_run(S.conn(), S.data_hash())


# A cleaned file is already cleaned: don't clip it again or drop signals for missing values
# (it has none). Constant/duplicate checks and scaling (PCA, MSPC) still apply.
CLEANED_FILE_SETTINGS = {"max_missing_frac": 1.0, "clip": False}


class EdaSource:
    """What the EDA & SPC page analyses: a saved cleaned file, chosen with
    ?src=cleaned:<file_id> (files come from Finalize cleaning & save)."""

    def __init__(self):
        src = request.args.get("src", "")
        if not src.startswith("cleaned:"):
            raise S.BadRequest("choose a cleaned file (src=cleaned:<file_id>); save one with "
                               "Finalize cleaning & save on the Data cleaning page")
        try:
            rec = db.get_cleaned_file(S.conn(), int(src.split(":", 1)[1]))
        except ValueError:
            rec = None
        if rec is None:
            raise S.BadRequest(f"unknown cleaned file {src!r}")
        path = config.DATA_DIR.parent / rec["path"]
        if not path.is_file():
            raise S.BadRequest(f"cleaned file is missing on disk: {rec['path']}")
        self.file_hash = rec["file_hash"]
        self.settings = validate_settings(CLEANED_FILE_SETTINGS)
        self.df = self.cached("df", lambda: _load_cleaned(path, rec["file_hash"]))

    def cached(self, name, fn):
        return S.cached_file(self.file_hash, name, fn)

    def ranking(self):
        return self.cached("ranking", lambda: analysis.ranking(self.df, self.settings))


def _load_cleaned(path: Path, expected_hash: str) -> pd.DataFrame:
    if ingest.file_hash(path) != expected_hash:
        raise S.BadRequest(f"{path.name} changed since it was saved (hash mismatch)")
    df = ingest.read_csv(path)
    return df.sort_values(["timestamp", "wafer_id"]).reset_index(drop=True)


# ---------- data ----------

@bp.get("/health")
def health():
    ing = db.latest_ingest(S.conn())
    return ok({"status": "ok", "ingested": ing is not None,
               "data_hash": ing["data_hash"][:12] if ing else None,
               "staged": ingest.staged(S.conn()) is not None})


def _names(sources):
    """Original file names for display (uploads are stored as '<key>__<name>')."""
    return {k: Path(v).name.split("__", 1)[-1] for k, v in sources.items()}


def _sources_from_upload():
    """Save the uploaded data file; ingestion from the UI never falls back to a default."""
    files = {k: f for k, f in request.files.items() if k in config.SOURCES and f.filename}
    if not files:
        raise S.BadRequest("choose a data file to ingest")
    folder = config.UPLOAD_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    folder.mkdir(parents=True, exist_ok=True)
    sources = {}
    for key, f in files.items():
        path = folder / f"{key}__{secure_filename(f.filename) or key}"
        f.save(path)
        sources[key] = path
    return sources


def _staged() -> bool:
    """?source=staged → the file loaded for review; otherwise the saved dataset."""
    return request.args.get("source") == "staged"


@bp.post("/ingest")
def ingest_data():
    """Load the chosen file for review (staging). Nothing is saved until /ingest/commit."""
    sources = _sources_from_upload()
    try:
        res = ingest.stage(S.conn(), sources)
    except (ingest.IngestError, ValueError, KeyError, pd.errors.ParserError) as e:
        raise S.BadRequest(f"could not ingest the chosen files: {e}") from e
    return ok({**res, "staged": True, "sources": _names(sources)})


@bp.get("/ingest/stage")
def ingest_stage():
    st = ingest.staged(S.conn())
    if st is None:
        return ok({"staged": False})
    return ok({"staged": True, "at": st["staged_at"], "data_hash": st["data_hash"][:12],
               "n_wafers": st["n_wafers"], "n_features": st["n_features"],
               "sources": _names(st["sources"])})


@bp.post("/ingest/commit")
def ingest_commit():
    """Finish ingestion: the reviewed file becomes the dataset every page uses."""
    try:
        res = ingest.commit(S.conn())
    except ingest.IngestError as e:
        raise S.BadRequest(str(e)) from e
    return ok({**res, "staged": False})


@bp.delete("/ingest/stage")
def ingest_discard():
    ingest.discard(S.conn())
    return ok({"staged": False})


@bp.get("/data/summary")
def data_summary():
    st = _staged()
    s = S.cached("summary", lambda: analysis.summary(S.dataset(st)), st)
    meta = ingest.staged(S.conn()) if st else db.latest_ingest(S.conn())
    return ok({**s, "staged": st,
               "ingest": {"at": meta["staged_at" if st else "ingested_at"],
                          "data_hash": meta["data_hash"][:12], "sources": _names(meta["sources"])},
               "figure": S.fig(S.cached("fig_fail_rate", lambda: plots.fail_rate(S.dataset(st)), st))})


@bp.get("/data/describe")
def data_describe():
    st = _staged()
    return ok(S.cached("describe", lambda: analysis.describe(S.dataset(st)), st))


def _selection_payload(st: bool):
    all_feats = feature_columns(S.dataset(st))
    sel = db.get_selection(S.conn(), S.source_hash(st))
    return {"available": all_feats, "selected": all_feats if sel is None else sel,
            "all": sel is None}


@bp.get("/features/selection")
def get_feature_selection():
    return ok(_selection_payload(_staged()))


@bp.put("/features/selection")
def put_feature_selection():
    st = _staged()
    body = request.get_json(silent=True) or {}
    feats = body.get("features")
    all_feats = feature_columns(S.dataset(st))
    if not isinstance(feats, list) or not feats:
        raise S.BadRequest("features must be a non-empty list of signal names")
    unknown = sorted(set(feats) - set(all_feats))
    if unknown:
        raise S.BadRequest(f"unknown signal(s): {', '.join(unknown[:5])}")
    chosen = [f for f in all_feats if f in set(feats)]          # keep file order
    db.set_selection(S.conn(), S.source_hash(st),
                     None if len(chosen) == len(all_feats) else chosen)
    return ok(_selection_payload(st))


INSPECT_KINDS = {            # kind: (min, max) number of variables
    "trend": (1, 6),
    "distribution": (1, 6),
    "scatter": (2, 2),
    "matrix": (2, 6),
    "correlation": (2, 40),
}


@bp.get("/inspect")
def inspect():
    """Plot chosen signals: trend over time, distribution, scatter, scatter matrix, correlation."""
    st = _staged()
    df = S.dataset(st)
    kind = request.args.get("kind", "trend")
    if kind not in INSPECT_KINDS:
        raise S.BadRequest(f"kind must be one of {list(INSPECT_KINDS)}")
    feats = [f for f in request.args.get("vars", "").split(",") if f]
    unknown = sorted(set(feats) - set(feature_columns(df)))
    if unknown:
        raise S.BadRequest(f"unknown signal(s): {', '.join(unknown[:5])}")
    lo, hi = INSPECT_KINDS[kind]
    if not lo <= len(feats) <= hi:
        need = f"exactly {lo}" if lo == hi else f"{lo} to {hi}"
        raise S.BadRequest(f"{kind} needs {need} variables (got {len(feats)})")
    log = request.args.get("log") == "1"
    if kind == "trend":
        _, test = analysis.split(df)
        split_at = test["timestamp"].min() if request.args.get("split") == "1" else None
        f = plots.inspect_trend(df, feats, split_at, log, smooth=request.args.get("smooth") == "1")
    elif kind == "distribution":
        f = plots.inspect_distribution(df, feats, log)
    elif kind == "scatter":
        f = plots.inspect_scatter(df, feats[0], feats[1], log)
    elif kind == "matrix":
        f = plots.inspect_matrix(df, feats)
    else:
        f = plots.inspect_correlation(df, feats)
    return ok({"figure": S.fig(f)})


# ---------- data cleaning ----------

def _selected_feats() -> list[str]:
    """Signals cleaning works on: the saved feature selection (all signals if none)."""
    all_feats = feature_columns(S.dataset())
    sel = db.get_selection(S.conn(), S.data_hash())
    return all_feats if sel is None else [f for f in all_feats if f in set(sel)]


def _selection_key(feats: list[str]) -> str:
    return hashlib.sha1(",".join(feats).encode()).hexdigest()[:12]


def _run_payload(run, feats):
    if run is None:
        return None
    return {"id": run["cleaning_id"], "at": run["created_at"], "settings": run["settings"],
            "summary": run["summary"],
            "selection_changed": run["selection_key"] != _selection_key(feats)}


@bp.get("/cleaning")
def cleaning_state():
    """Settings (latest run's, else defaults) and the latest run. No figures: the page
    shows the before/after comparison only after Pre-clean (GET /cleaning/compare)."""
    feats = _selected_feats()
    run = _cleaning_run()
    return ok({"defaults": validate_settings(None),
               "settings": run["settings"] if run else validate_settings(None),
               "labels": RULE_LABELS, "n_selected": len(feats),
               "n_available": len(feature_columns(S.dataset())),
               "run": _run_payload(run, feats),
               "saved_file": db.latest_cleaned_file(S.conn(), S.data_hash())})


@bp.get("/cleaning/status")
def cleaning_status():
    run = _cleaning_run()
    return ok({"run": _run_payload(run, _selected_feats())})


@bp.post("/cleaning/run")
def cleaning_run():
    """Execute cleaning with the given settings; training and EDA then use them."""
    body = request.get_json(silent=True) or {}
    try:
        settings = validate_settings(body.get("settings"))
    except ValueError as e:
        raise S.BadRequest(str(e)) from e
    feats = _selected_feats()
    try:
        summary = analysis.run_cleaning(S.dataset(), feats, settings)
    except ValueError as e:
        raise S.BadRequest(f"cleaning failed: {e}") from e
    db.add_cleaning_run(S.conn(), S.data_hash(), settings, _selection_key(feats), summary)
    return ok({"run": _run_payload(_cleaning_run(), feats)}), 201


def _require_cleaning_run():
    run = _cleaning_run()
    if run is None:
        raise S.BadRequest("data has not been pre-cleaned yet: "
                           "click Pre-clean on the Data cleaning page")
    return run


@bp.get("/cleaning/compare")
def cleaning_compare():
    """Before/after comparison figures of the latest run."""
    run = _require_cleaning_run()
    feats = _selected_feats()
    f = S.cached(f"clean_cmp:{run['cleaning_id']}:{_selection_key(feats)}",
                 lambda: analysis.cleaning_compare(S.dataset(), feats, run["settings"]))
    return ok({"default_signal": f["default_signal"],
               "figures": {k: S.fig(v) for k, v in f.items() if k != "default_signal"}})


@bp.post("/cleaning/finalize")
def cleaning_finalize():
    """Finalize cleaning: apply the latest pre-clean's settings and save the cleaned data as a
    CSV in data/cleaned/ (same layout as an input file, so it can be ingested again)."""
    run = _require_cleaning_run()
    body = request.get_json(silent=True) or {}
    if "settings" in body:
        try:
            if validate_settings(body["settings"]) != run["settings"]:
                raise S.BadRequest("the settings changed since the last pre-clean: "
                                   "click Pre-clean first, then finalize")
        except ValueError as e:
            raise S.BadRequest(str(e)) from e
    feats = _selected_feats()
    if _selection_key(feats) != run["selection_key"]:
        raise S.BadRequest("the feature selection changed since the last pre-clean: "
                           "click Pre-clean first, then finalize")
    out = analysis.cleaned_frame(S.dataset(), feats, run["settings"])
    src = Path(next(iter(db.latest_ingest(S.conn())["sources"].values()))).name.split("__", 1)[-1]
    config.CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = config.CLEANED_DIR / f"{Path(src).stem}_cleaned_{stamp}.csv"
    out.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S", float_format="%.10g")
    try:
        rel = str(path.relative_to(config.DATA_DIR.parent))
    except ValueError:
        rel = str(path)
    n_signals = out.shape[1] - 3
    db.add_cleaned_file(S.conn(), run["cleaning_id"], S.data_hash(), rel,
                        ingest.file_hash(path), len(out), n_signals)
    return ok({"saved_file": db.latest_cleaned_file(S.conn(), S.data_hash())}), 201


@bp.get("/cleaning/signal")
def cleaning_signal():
    run = _require_cleaning_run()
    feats = _selected_feats()
    f = request.args.get("feature")
    if f not in feats:
        raise S.BadRequest(f"{f!r} is not one of the selected signals")
    r = analysis.cleaning_signal(S.dataset(), feats, run["settings"], f)
    return ok({"dropped": r["dropped"], "hist": S.fig(r["hist"]), "trend": S.fig(r["trend"])})


@bp.get("/data/wafers/<wafer_id>")
def wafer(wafer_id):
    df = S.dataset()
    row = df[df["wafer_id"] == wafer_id]
    if row.empty:
        raise S.BadRequest(f"unknown wafer {wafer_id!r}")
    r = row.iloc[0]
    return ok({"wafer_id": wafer_id, "timestamp": f"{r['timestamp']:%Y-%m-%d %H:%M:%S}",
               "fail": int(r["fail"]),
               "signals": {c: (None if pd.isna(r[c]) else float(r[c])) for c in feature_columns(df)}})


# ---------- statistics / EDA ----------
# Every endpoint here needs ?src=cleaned:<file_id>: the EDA page only analyses saved
# cleaned files (see EdaSource).

@bp.get("/cleaned-files")
def cleaned_files():
    """Saved cleaned files with a short description, for the EDA page's source picker."""
    out = []
    for f in db.list_cleaned_files(S.conn()):
        path = config.DATA_DIR.parent / f["path"]
        info = {"file_id": f["file_id"], "name": path.name, "path": f["path"],
                "created_at": f["created_at"], "n_wafers": f["n_wafers"],
                "n_signals": f["n_signals"], "cleaning_id": f["cleaning_id"],
                "settings": f["settings"], "file_hash": f["file_hash"][:12],
                "source": db.source_name(S.conn(), f["data_hash"]),
                "current_data": f["data_hash"] == S.data_hash(),
                "exists": path.is_file()}
        if info["exists"]:
            info["size_kb"] = round(path.stat().st_size / 1024)
            try:
                df = S.cached_file(f["file_hash"], "df", lambda: _load_cleaned(path, f["file_hash"]))
                info.update(n_fail=int(df["fail"].sum()),
                            start=f"{df['timestamp'].min():%Y-%m-%d}",
                            end=f"{df['timestamp'].max():%Y-%m-%d}")
            except S.BadRequest as e:
                info["problem"] = str(e)
        out.append(info)
    return ok(out)


@bp.get("/stats/ranking")
def stats_ranking():
    top = int(request.args.get("top", 50))
    src = EdaSource()
    r = src.ranking()
    return ok({"n_tested": len(r), "n_significant": int((r["q_value"] < 0.05).sum()),
               "n_wafers": len(src.df), "rows": r.head(top).to_dict(orient="records")})


@bp.get("/eda/volcano")
def eda_volcano():
    src = EdaSource()
    return ok(S.fig(src.cached("fig_volcano", lambda: plots.volcano(src.ranking()))))


@bp.get("/eda/distribution")
def eda_distribution():
    src = EdaSource()
    f = _feature_arg(src.df, src.ranking()["feature"].iloc[0])
    return ok(S.fig(plots.distribution(src.df, f)))


@bp.get("/eda/correlation")
def eda_correlation():
    top = min(int(request.args.get("top", 30)), 80)
    src = EdaSource()
    c = src.cached(f"corr_{top}", lambda: analysis.correlation(src.df, src.ranking(), top))
    return ok(S.fig(c["figure"]))


@bp.get("/eda/pca")
def eda_pca():
    src = EdaSource()
    p = src.cached("pca", lambda: analysis.pca_view(src.df, src.settings))
    return ok({"explained": p["explained"], "notes": p["notes"], "figure": S.fig(p["figure"])})


@bp.get("/spc")
def spc():
    src = EdaSource()
    f = _feature_arg(src.df, src.ranking()["feature"].iloc[0])
    s = analysis.spc(src.df, f)
    return ok({"feature": f, "limits": s["limits"], "violations_test": s["violations_test"],
               "figure": S.fig(s["figure"])})


def _mspc(src: EdaSource):
    return src.cached("mspc", lambda: analysis.mspc(src.df, src.settings))


@bp.get("/mspc")
def mspc():
    src = EdaSource()
    _, sc, stats = _mspc(src)
    train_end = sc.loc[sc["phase"] == "test", "timestamp"].iloc[0]
    fig = src.cached("fig_mspc", lambda: plots.mspc_chart(sc, stats, train_end))
    top = sc[sc["phase"] == "test"].assign(ratio=lambda d: d["q"] / stats["q_limit"])
    top = top.sort_values("ratio", ascending=False).head(10)
    return ok({"stats": stats, "figure": S.fig(fig),
               "top_alarms": [{"wafer_id": r.wafer_id, "fail": int(r.fail),
                               "t2": r.t2, "q": r.q} for r in top.itertuples()]})


@bp.get("/mspc/contrib/<wafer_id>")
def mspc_contrib(wafer_id):
    src = EdaSource()
    mon, sc, _ = _mspc(src)
    stat = request.args.get("stat", "q")
    if stat not in ("t2", "q"):
        raise S.BadRequest("stat must be 't2' or 'q'")
    df = src.df
    row = df[df["wafer_id"] == wafer_id]
    if row.empty:
        raise S.BadRequest(f"unknown wafer {wafer_id!r}")
    c = mon.contributions(row[feature_columns(df)])
    top = c.reindex(c[stat].abs().sort_values(ascending=False).index).head(15)
    return ok({"wafer_id": wafer_id, "stat": stat, "top": top.to_dict(orient="records"),
               "figure": S.fig(plots.contribution_bar(c, stat, wafer_id))})


# ---------- models ----------

@bp.get("/models")
def list_models():
    return ok([{"key": k, "label": v["label"],
                "params": {p: x for p, x in v.items() if p != "label"}}
               for k, v in config.MODELS.items()])


@bp.post("/train")
def train_model():
    body = request.get_json(silent=True) or {}
    key = body.get("model")
    if key not in config.MODELS:
        raise S.BadRequest(f"model must be one of {list(config.MODELS)}")
    cv = tuple(body.get("cv", []))
    if not set(cv) <= {"time", "stratified"}:
        raise S.BadRequest("cv may contain 'time' and/or 'stratified'")
    try:
        selection = validate_selection(body.get("selection"))
    except ValueError as e:
        raise S.BadRequest(str(e)) from e
    run = _require_cleaning_run()
    try:
        res = train.run_experiment(S.conn(), S.dataset(), key, S.data_hash(), cv,
                                   features=db.get_selection(S.conn(), S.data_hash()),
                                   cleaning=run["settings"], cleaning_run=run["cleaning_id"],
                                   selection=selection)
    except ValueError as e:      # e.g. every selected signal is removed by the cleaning rules
        raise S.BadRequest(f"could not train {config.MODELS[key]['label']} on the selected "
                           f"signals: {e}") from e
    return ok(res), 201


@bp.get("/runs")
def runs():
    return ok([{k: r[k] for k in ("run_id", "created_at", "model", "data_hash", "split", "n_train",
                                  "n_test", "threshold", "metrics", "cv_metrics", "fit_seconds")}
               | {"label": config.MODELS.get(r["model"], {}).get("label", r["model"]),
                  "data_hash": r["data_hash"][:12],
                  "n_signals": _n_signals(r["params"]),
                  "selection": {k: v for k, v in r["params"].get("selection", {}).items()
                                if k != "used"}}
               for r in db.list_runs(S.conn())])


def _n_signals(params: dict) -> int | None:
    """Signals the model was trained on. Runs saved before `n_model` was recorded fall
    back to the selector's count, then to the Ingest selection."""
    sig = params.get("signals", {})
    if "n_model" in sig:
        return sig["n_model"]
    return (params.get("selection") or {}).get("n_used") or sig.get("n_selected")


def _latest_per_model():
    seen, rows = set(), []
    for r in db.list_runs(S.conn()):
        if r["model"] in seen or r["data_hash"] != S.data_hash():
            continue
        seen.add(r["model"])
        rows.append(r)
    order = list(config.MODELS)
    return sorted(rows, key=lambda r: order.index(r["model"]) if r["model"] in order else 99)


def _run_display_name(r) -> str:
    """Unique, readable name for a run in the comparison: model · time · selection."""
    label = config.MODELS.get(r["model"], {}).get("label", r["model"])
    when = datetime.fromisoformat(r["created_at"]).strftime("%m-%d %H:%M:%S")
    sel = r["params"].get("selection") or {}
    parts = [f"top {sel['top_n']}"] if sel.get("top_n") else []
    parts += [f"|r|≤{sel['max_corr']}"] if sel.get("max_corr") else []
    return f"{label} · {when}" + (f" · {', '.join(parts)}" if parts else "")


@bp.get("/runs/compare")
def runs_compare():
    """Compare the runs given in ?runs=id1,id2,… (in that order); without it, the latest
    run of each model on the current data."""
    ids = [i for i in request.args.get("runs", "").split(",") if i]
    if ids:
        by_id = {r["run_id"]: r for r in db.list_runs(S.conn())}
        rows = [by_id[i] for i in ids if i in by_id]
    else:
        rows = _latest_per_model()
    if not rows:
        return ok({"rows": [], "figure": None})
    table = pd.DataFrame([{"run_id": r["run_id"], "model": r["model"],
                           "label": _run_display_name(r), **r["metrics"],
                           **{f"cv_{s}_ber": c["mean"]["ber"] for s, c in (r["cv_metrics"] or {}).items()}}
                          for r in rows])
    return ok({"rows": table.to_dict(orient="records"),
               "figure": S.fig(plots.model_comparison(table))})


def _run_or_400(run_id):
    run = db.get_run(S.conn(), run_id)
    if run is None:
        raise S.BadRequest(f"unknown run {run_id!r}")
    return run


@bp.delete("/runs/<run_id>")
def run_delete(run_id):
    """Remove a run from the registry: its predictions, its row, and its artifact folder."""
    run = _run_or_400(run_id)
    folder = (config.BASE_DIR / run["artifact_dir"]).resolve()
    runs_root = (config.ARTIFACT_DIR / "runs").resolve()
    db.delete_run(S.conn(), run_id)
    if folder.parent == runs_root and folder.is_dir():      # never delete outside artifacts/runs
        shutil.rmtree(folder)
    return ok({"deleted": run_id})


@bp.get("/runs/<run_id>")
def run_detail(run_id):
    run = _run_or_400(run_id)
    return ok({**run, "label": config.MODELS[run["model"]]["label"],
               "figures": train.load_figures(run)})


@bp.get("/runs/<run_id>/report")
def run_report(run_id):
    """Self-contained HTML report for one run (open offline, attach to an email)."""
    run = _run_or_400(run_id)
    figs = train.load_figures(run)
    m = run["metrics"]
    label = config.MODELS[run["model"]]["label"]
    parts = [pio.to_html(go.Figure(f), full_html=False,
                         include_plotlyjs=(i == 0))
             for i, f in enumerate(f for k, f in figs.items() if k != "roc_pr")]  # older runs
    rows = "".join(f"<tr><td>{k}</td><td>{v:.3f}</td></tr>" for k, v in m.items()
                   if isinstance(v, float))
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{label} report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#14213D}}
table{{border-collapse:collapse}}td{{border:1px solid #D9DEE5;padding:4px 10px}}</style></head>
<body><h1>{label}</h1><p>Run <code>{run_id}</code> · data {run['data_hash'][:12]} ·
trained on {run['n_train']} wafers, tested on the next {run['n_test']} (time-ordered) ·
threshold {run['threshold']:.3g}</p><table>{rows}</table>{''.join(parts)}</body></html>"""
    return Response(html, mimetype="text/html")


@bp.post("/predict")
def predict():
    """Score wafers with a registered model.

    Body: {"run_id": "...", "wafer_ids": ["W0001", ...]}
       or {"run_id": "...", "records": [{"f000": 3030.9, ...}, ...]} (missing signals → NaN)
    """
    body = request.get_json(silent=True) or {}
    run = _run_or_400(body.get("run_id"))
    bundle = train.load_model(run)
    feats = bundle["features"]
    if "wafer_ids" in body:
        df = S.dataset()
        X = df[df["wafer_id"].isin(body["wafer_ids"])]
        ids = X["wafer_id"].tolist()
        X = X[feats]
    elif "records" in body:
        X = pd.DataFrame(body["records"]).reindex(columns=feats).astype(float)
        ids = list(range(len(X)))
    else:
        raise S.BadRequest("send 'wafer_ids' or 'records'")
    if X.empty:
        raise S.BadRequest("no matching wafers")
    s = models.scores(bundle["model"], bundle["key"], X)
    pred = bundle["model"].predict(X)
    return ok({"run_id": run["run_id"], "threshold": bundle["threshold"],
               "predictions": [{"id": i, "score": float(a), "predicted_fail": bool(b)}
                               for i, a, b in zip(ids, s, pred)]})
