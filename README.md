# FAB DATA PIPELINE (Flask + Plotly)

End-to-end pipeline on the UCI SECOM semiconductor dataset (1,567 wafers × 590 sensor signals,
104 fails): ingestion → data cleaning → statistics / EDA / SPC → model training → validation →
reporting, exposed as a JSON API and a dashboard.

## About

In a semiconductor fab every wafer passes through hundreds of process steps, and each tool logs
sensor readings (temperatures, pressures, flows, …) along the way. Only at the end does a line
test say whether the wafer **passed or failed**. A process engineer wants to know two things:

1. **Which signals are linked to failures?** That points to the process step to fix.
2. **Can failures be predicted early** from the sensor data, before the final test?

SECOM is a real, hard example of this problem. It has 590 anonymised signals, many missing values,
constant and duplicated columns, outliers, and only 6.6% fails. This project is a complete,
traceable workflow for it, the way a fab data team would run it:

| Step | What it does |
|---|---|
| **1 · Ingestion & integration** | Upload a wafer CSV, validate it, review it (data description, signal plots, feature selection) before saving it to SQLite |
| **2 · Data cleaning** | Drop mostly-missing, constant and duplicate signals, clip outliers and impute gaps, with settings you choose; compare before vs after and save the cleaned file |
| **3 · Statistics, EDA & process control** | Rank signals by how well they separate pass from fail (Mann-Whitney, FDR-corrected), volcano / distribution / correlation / PCA plots, Shewhart I-charts with Western Electric rules, and a multivariate PCA monitor (Hotelling T², Q) with per-signal contributions for alarms |
| **4 · Model training & validation** | Train 7 classifiers (baseline, L1 logistic regression, PCA-LDA, shrinkage LDA, PLS-DA, random forest, XGBoost) on a time-ordered split, compare them by balanced error rate, recall on fails and PR-AUC, export an HTML report and score new wafers |

Everything is done without leaking test data into training (see [Design decisions](#design-decisions)),
and every run is stored with its data version, settings and per-wafer predictions, so any result
can be traced back and reproduced.

## Screenshots

| | |
|---|---|
| ![Ingestion & integration](docs/screenshots/1-ingestion.png) | ![Data cleaning](docs/screenshots/2-cleaning.png) |
| **1 · Ingestion & integration** | **2 · Data cleaning** |
| ![Statistics, EDA & SPC](docs/screenshots/3-eda.png) | ![Model training & validation](docs/screenshots/4-models.png) |
| **3 · Statistics, EDA & process control** | **4 · Model training & validation** |

## Data source

**SECOM** — UCI Machine Learning Repository, dataset #179
<https://archive.ics.uci.edu/dataset/179/secom>

> McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository.
> <https://doi.org/10.24432/C54305>

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Sensor and process-measurement signals collected from a semiconductor manufacturing line.
Each row is one production entity (wafer); the label is the in-house line test result.

| File | Content |
|---|---|
| `secom.data` | 1,567 rows × 590 space-separated signals; missing values are `NaN` |
| `secom_labels.data` | per row: label (`-1` pass / `1` fail) and timestamp `dd/mm/yyyy HH:MM:SS` |

The signals are anonymised (no names or units), 4.5% of the values are missing, and the
classes are imbalanced (104 fails, 6.6%). The data are **not** included in this repository.

### Getting the data

1. Download the two files from the UCI page above.
2. Put them in `../data/secom/` (the `data/` folder sits **next to** this project folder):

   ```
   Projects/
   ├── data/
   │   └── secom/
   │       ├── secom.data
   │       └── secom_labels.data
   └── SECOM/          ← this project
   ```
3. Merge them into the single CSV the pipeline reads:

   ```bash
   python merge_secom.py        # → ../data/secom/secom.csv  (wafer_id, timestamp, label, f000 … f589)
   ```

   Rows of the two files are joined by position; `wafer_id` (`W0001` …) is assigned in file order.

## Run

Requires Python 3.10+ (the author uses the conda env `AOI`).

```bash
conda activate AOI
cd SECOM
pip install -r requirements.txt
python run_pipeline.py --cv time stratified   # ingest + train all models (CLI)
python run_pipeline.py --models xgboost pls_da --skip-ingest --top-n 40 --max-corr 0.95
python serve.py                               # dashboard at http://127.0.0.1:5000
python -m pytest -q                           # unit + end-to-end API tests
```

From Windows the server in WSL is reachable at the same `http://127.0.0.1:5000`.
`tests/test_api.py` runs on the real SECOM file and is skipped if `../data/secom/secom.csv` is
missing; the other tests use a small synthetic dataset.

## Dashboard

| Page | |
|---|---|
| `/` Overview | ingest a wafer CSV (review, then save), counts, train/test split, fail rate over time |
| `/cleaning` Data cleaning | choose cleaning settings, pre-clean, compare before/after, save the cleaned CSV |
| `/eda` EDA | signal ranking, volcano, distributions, correlation, PCA, SPC and PCA-monitor charts |
| `/models` Models | train models, compare runs, inspect results, download reports, score wafers |

### Ingest file format

One CSV: `timestamp` (`YYYY-MM-DD HH:MM:SS`), `label` (`-1` pass / `1` fail), optional
`wafer_id` (unique), and every other column a numeric signal. Columns named `fNNN` keep their
names (so a cleaned file with some signals dropped stays traceable); other headers are renamed
`f000`, `f001`, … by position.

## Layout

| Path | What |
|---|---|
| `config.py` | paths, cleaning thresholds, split, model hyper-parameters |
| `merge_secom.py` | one-off: merge `secom.data` + `secom_labels.data` → `../data/secom/secom.csv` |
| `pipeline/ingest.py` | read + validate a wafer CSV, stage / commit to SQLite |
| `pipeline/clean.py` | settings validation, shared `clean_steps`, profile + `ColumnFilter` / `QuantileClipper` (scikit-learn transformers) |
| `pipeline/analysis.py` | cleaning, EDA and SPC analyses (data + figures) |
| `pipeline/stats.py` | Mann-Whitney + BH-FDR ranking, I-chart limits, Western Electric rules |
| `pipeline/mspc.py` | PCA monitor: Hotelling T², Q/SPE, contributions |
| `pipeline/models.py` | 7 models as Pipelines (cleaning inside), PLS-DA, threshold tuning, importance |
| `pipeline/selection.py` | in-pipeline signal selection: top-N ranked signals, skip correlated ones |
| `pipeline/evaluate.py` | time-ordered split, BER / recall / PR-AUC, time-series & stratified CV |
| `pipeline/train.py` | run an experiment, save model + figures, register the run |
| `pipeline/plots.py` | all Plotly figures |
| `pipeline/db.py` | SQLite schema and queries |
| `app/` | Flask factory, JSON API (`api.py`), dashboard pages (`pages.py`, `templates/`, `static/`) |
| `config.DB_PATH` | SQLite: `wafers`, `measurements`, `ingest_log`, staging tables, `feature_selection`, `cleaning_runs`, `cleaned_files`, `runs`, `predictions`. In WSL with the project on `/mnt/c` it lives at `~/.local/share/fab-data-pipeline/secom.db` (SQLite on `/mnt/c` is very slow and locks), otherwise `db/secom.db`; override with `FAB_DB_PATH` |
| `artifacts/runs/<run_id>/` | `model.joblib`, `figures.json`, `importance.csv` |
| `../data/uploads/`, `../data/cleaned/` | uploaded CSVs (one folder per upload), saved cleaned CSVs |

Models (`config.MODELS`): `dummy`, `logreg_l1`, `pca_lda`, `shrink_lda`, `pls_da`,
`random_forest`, `xgboost`.

## API

All endpoints are under `/api`. Most GET endpoints accept `?source=staged` to work on the file loaded
for review instead of the saved data.

| Method | Endpoint | |
|---|---|---|
| GET | `/api/health` | status + data hash |
| POST | `/api/ingest` | stage an uploaded wafer CSV (multipart field `data`) for review |
| GET / DELETE | `/api/ingest/stage` | the staged file's summary / discard it |
| POST | `/api/ingest/commit` | finish ingestion (save as active data) |
| GET | `/api/data/summary` | counts, split, source files, weekly fail-rate figure |
| GET | `/api/data/describe` | per-signal descriptive statistics |
| GET / PUT | `/api/features/selection` | signals used for training (`{"features": [...]}`) |
| GET | `/api/inspect?kind=trend\|distribution\|scatter\|matrix\|correlation` | plot chosen signals |
| GET | `/api/cleaning`, `/api/cleaning/status` | cleaning settings and the latest pre-clean run |
| POST | `/api/cleaning/run` | pre-clean with `{settings}`; training/EDA then use these settings |
| GET | `/api/cleaning/compare`, `/api/cleaning/signal?feature=` | before/after comparison of the latest pre-clean |
| POST | `/api/cleaning/finalize` | apply the latest pre-clean and save the cleaned CSV to `../data/cleaned/` |
| GET | `/api/data/wafers/<id>` | one wafer's raw signals |
| GET | `/api/cleaned-files` | saved cleaned files with rows, signals, fails, dates, settings |
| GET | `/api/stats/ranking?top=50` | signal ranking (AUC, p, q); all EDA/SPC endpoints require `&src=cleaned:<id>` (a saved cleaned file) |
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

* **No leakage**: cleaning, imputation, clipping, scaling, PCA, signal selection and threshold
  tuning are all inside the model Pipeline, so they are re-fitted in every training fold; SPC /
  MSPC limits and signal rankings come from the training period only.
* **Time-ordered validation**: the newest 30% of wafers are the test set. Stratified 10-fold CV is
  reported only to compare with the published UCI baseline.
* **Imbalance**: BER, recall on fails and PR-AUC; the alarm threshold is tuned for balanced
  accuracy with an inner CV.
* **Traceability**: every run stores the data hash, parameters, split, threshold and metrics;
  every prediction is stored per wafer.
