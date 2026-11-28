# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Fab data pipeline on the UCI SECOM semiconductor dataset (1,567 wafers × 590 sensor signals, 104 fails): ingest → clean → stats/EDA/SPC → train → validate → report, served as a Flask JSON API + Plotly dashboard. `README.md` has the full API endpoint table and module layout.

## Commands

Run inside the `AOI` conda env (the README runs it from WSL; the Windows browser reaches the WSL server at the same URL).

```bash
conda activate AOI
python merge_secom.py                         # one-off: UCI secom.data + secom_labels.data → ../data/secom/secom.csv
python run_pipeline.py --cv time stratified   # ingest + train all models from the CLI
python run_pipeline.py --models xgboost pls_da --skip-ingest --top-n 40 --max-corr 0.95
python serve.py                               # dashboard + API at http://127.0.0.1:5000 (debug=True)
python -m pytest -q                           # all tests
python -m pytest tests/test_cleaning.py -q    # one file
python -m pytest tests/test_cleaning.py::test_name -q
```

- Data lives **outside** the repo: `config.DATA_DIR = <repo>/../data` (`secom/`, `uploads/`, `cleaned/`). `tests/test_api.py` is skipped when `../data/secom/secom.csv` is missing; the other tests use the synthetic `toy` fixture in `tests/conftest.py`.
- `test_api.py` monkeypatches `config.ARTIFACT_DIR` / `UPLOAD_DIR` / `CLEANED_DIR` and uses a temp DB so it never touches the real run registry — follow the same pattern in new end-to-end tests.
- DB path: `FAB_DB_PATH` env var, else `db/secom.db`, except when the repo is under `/mnt/` (WSL on a Windows drive) it goes to `~/.local/share/fab-data-pipeline/secom.db` because SQLite on `/mnt/c` is ~200× slower and causes "database is locked" during concurrent ingests.

## Architecture

**Layers.** `pipeline/` is Flask-free library code; `app/` is the web layer (`create_app` factory in `app/__init__.py`, `api.py` JSON blueprint, `pages.py` HTML pages with `templates/` + `static/app.js`). `run_pipeline.py` is a CLI over the same `pipeline` functions. All tunables (cleaning defaults, split, CV, model hyper-parameters, MSPC) are in `config.py`; `config.MODELS` keys (`dummy`, `logreg_l1`, `pca_lda`, `shrink_lda`, `pls_da`, `random_forest`, `xgboost`) are the model ids used across CLI, API and run ids.

**Data versioning by hash.** Every ingest records a `data_hash` (`db.latest_ingest`). Cleaning runs, feature selection, cleaned files and model runs are all keyed to it. `app/services.py` caches the loaded DataFrame and expensive analyses per data hash (`cached()`), so re-ingesting invalidates caches automatically; cleaned files opened on the EDA page have their own small LRU (`cached_file`, keyed by file sha256). Call `services.reset_cache()` if you change cached state out of band.

**Ingest is two-phase.** `POST /api/ingest` *stages* an uploaded CSV into `stage_`-prefixed tables (`ingest.stage`), which can be reviewed (`staged=True` variants) and then committed (`ingest.commit`) or discarded. Input CSV contract (`ingest.read_csv`): `timestamp` (ISO), `label` (-1 pass / 1 fail → internal `fail` 0/1), optional `wafer_id`, every other column numeric; `fNNN` names are preserved (so cleaned files with dropped signals stay traceable), otherwise renamed positionally.

**Cleaning flow.** Settings are validated by `clean.validate_settings` (defaults = `config.CLEANING`). The Data cleaning page runs a "pre-clean" stored in `cleaning_runs`; training and EDA then use the latest run's settings (the CLI registers a default run if none exists). "Finalize" writes a cleaned CSV to `../data/cleaned/` and records it in `cleaned_files`; EDA/SPC endpoints require `src=cleaned:<id>`.

**No-leakage rule (keep it).** Cleaning (`ColumnFilter`, `QuantileClipper`, imputation), scaling, PCA, in-pipeline signal selection (`selection.SignalSelector`: top-N ranked + correlation skip) and threshold tuning (`TunedThresholdClassifierCV`, balanced accuracy, inner 5-fold) all live **inside** the sklearn Pipeline built by `models.build`, so they refit per CV fold. Analyses that learn from data (rankings, SPC/MSPC limits) use only the training period from `evaluate.time_split` (newest 30% = test). Don't fit anything on the full dataset or the test period.

**Evaluation.** Primary metric is BER (plus recall on fails, PR-AUC) on the time-ordered holdout; `time` (expanding TimeSeriesSplit) CV is the meaningful one, `stratified` 10-fold is only for comparison with the published UCI baseline. `pls_da` scores via `decision_function`, everything else via `predict_proba` (`models.response_method`).

**Run registry.** `train.run_experiment` writes `artifacts/runs/<YYYYmmdd-HHMMSS>-<model>-<hex4>/` (`model.joblib` = dict with model/key/features/threshold, `figures.json`, `importance.csv`) and registers the run + per-wafer predictions in SQLite with data hash, params, split, threshold and metrics. Deleting a run must remove predictions, registry row and the folder (`DELETE /api/runs/<id>`).

**Figures.** All Plotly figures are built in `pipeline/plots.py`; API responses convert them with `services.fig()` and pass payloads through `services.clean_json()` (NaN/inf → null, numpy → Python). plotly.js is served locally from `/vendor/plotly.js` (bundled with plotly.py, so versions match and it works offline).

**Errors.** Raise `services.NotIngested` (→ 409), `services.NotStaged` (→ 409) or `services.BadRequest` (→ 400) from API code rather than building error responses by hand.
