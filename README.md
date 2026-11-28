# FAB DATA PIPELINE (Flask + Plotly)

End-to-end pipeline on the UCI SECOM semiconductor dataset (1,567 wafers × 590 sensor signals,
104 fails): ingestion → data cleaning → statistics / EDA / SPC → model
training → validation → reporting, exposed as a JSON API and a dashboard.

## Run

```bash
conda activate AOI
cd secom-app
python run_pipeline.py --cv time stratified   # ingest + train all models (CLI)
python serve.py                               # dashboard at http://127.0.0.1:5000
python -m pytest -q                           # unit + end-to-end API tests
```

From Windows the server in WSL is reachable at the same `http://127.0.0.1:5000`.

## Layout

| Path | What |
|---|---|
| `config.py` | paths, cleaning thresholds, split, model hyper-parameters |
| `pipeline/ingest.py` | read + validate the merged wafer CSV, load SQLite |
| `merge_secom.py` | one-off: merge `secom.data` + `secom_labels.data` → `data/secom/secom.csv` |
| `pipeline/clean.py` | settings validation, shared `clean_steps`, profile + `ColumnFilter` / `QuantileClipper` (scikit-learn transformers) |
| `pipeline/stats.py` | Mann-Whitney + BH-FDR ranking, I-chart limits, Western Electric rules |
| `pipeline/mspc.py` | PCA monitor: Hotelling T², Q/SPE, contributions |
| `pipeline/models.py` | 7 models as Pipelines (cleaning inside), PLS-DA, threshold tuning, importance |
| `pipeline/selection.py` | in-pipeline signal selection: top-N ranked signals, skip correlated ones |
| `pipeline/evaluate.py` | time-ordered split, BER / recall / PR-AUC, time-series & stratified CV |
| `pipeline/train.py` | run an experiment, save model + figures, register the run |
| `pipeline/plots.py` | all Plotly figures |
| `app/` | Flask factory, JSON API (`api.py`), dashboard pages |
| `config.DB_PATH` | SQLite: `wafers`, `measurements`, `ingest_log`, staging tables, `feature_selection`, `cleaning_runs`, `cleaned_files`, `runs`, `predictions`. In WSL with the project on `/mnt/c` it lives at `~/.local/share/fab-data-pipeline/secom.db` (Windows: `\\wsl$\Ubuntu\home\bbj29\.local\share\fab-data-pipeline\secom.db`), otherwise `db/secom.db`; override with `FAB_DB_PATH` |
| `artifacts/runs/<run_id>/` | `model.joblib`, `figures.json`, `importance.csv` |

## API

| Method | Endpoint | |
|---|---|---|
| GET | `/api/health` | status + data hash |
| POST | `/api/ingest` | stage an uploaded wafer CSV (multipart field `data`) for review |
| POST / DELETE | `/api/ingest/commit`, `/api/ingest/stage` | finish ingestion (save as active data) / discard |
| GET | `/api/data/summary` | counts, split, source files, weekly fail-rate figure |
| GET | `/api/cleaning` | cleaning settings and the latest pre-clean run |
| POST | `/api/cleaning/run` | Pre-clean with `{settings}`; training/EDA then use these settings |
| GET | `/api/cleaning/compare`, `/api/cleaning/signal?feature=` | before/after comparison of the latest pre-clean |
| POST | `/api/cleaning/finalize` | apply the latest pre-clean and save the cleaned CSV to `data/cleaned/` |
| GET | `/api/data/wafers/<id>` | one wafer's raw signals |
| GET | `/api/stats/ranking?top=50` | signal ranking (AUC, p, q); all EDA/SPC endpoints require `&src=cleaned:<id>` (a saved cleaned file) |
| GET | `/api/cleaned-files` | saved cleaned files with rows, signals, fails, dates, settings |
| GET | `/api/eda/{volcano,distribution?feature=,correlation?top=,pca}` | Plotly figures |
| GET | `/api/spc?feature=` | I-chart + Western Electric violations |
| GET | `/api/mspc`, `/api/mspc/contrib/<id>?stat=q` | PCA T²/Q monitor, contributions |
| GET | `/api/models` | model catalogue |
| POST | `/api/train` `{"model": "xgboost", "cv": ["time"], "selection": {"top_n": 40, "max_corr": 0.9}}` | train + register a run (`selection` optional: in-pipeline top-N / correlation filter) |
| GET | `/api/runs`, `/api/runs/<id>`, `/api/runs/compare?runs=<id>,<id>` | run registry; compare the given runs (default: latest per model) |
| DELETE | `/api/runs/<id>` | delete a run: its predictions, registry row and `artifacts/runs/<id>/` folder |
| GET | `/api/runs/<id>/report` | self-contained HTML report |
| POST | `/api/predict` `{"run_id": "...", "wafer_ids": [...]}` or `"records": [...]` | score wafers |

## Design decisions

* **No leakage**: cleaning, imputation, clipping, scaling, PCA and threshold tuning are all inside
  the model Pipeline, so they are re-fitted in every training fold; SPC / MSPC limits come from
  the training period only.
* **Time-ordered validation**: the newest 30% of wafers are the test set. Stratified 10-fold CV is
  reported only to compare with the published UCI baseline.
* **Imbalance**: BER, recall on fails and PR-AUC; the alarm threshold is tuned for balanced
  accuracy with an inner CV.
* **Traceability**: every run stores the data hash, parameters, split, threshold and metrics;
  every prediction is stored per wafer.
