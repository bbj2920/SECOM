"""Central configuration for the SECOM pipeline and the Flask app."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"


def _default_db_path() -> Path:
    # SQLite on a Windows drive mounted in WSL (/mnt/c/...) is ~200x slower: a full read
    # of the measurements table takes over a minute and holds a read lock the whole time,
    # so a concurrent ingest fails with "database is locked". Keep the DB on Linux there.
    if str(BASE_DIR).startswith("/mnt/"):
        return Path.home() / ".local" / "share" / "fab-data-pipeline" / "secom.db"
    return BASE_DIR / "db" / "secom.db"


DB_PATH = Path(os.environ.get("FAB_DB_PATH") or _default_db_path())
ARTIFACT_DIR = BASE_DIR / "artifacts"

RANDOM_STATE = 42

# Raw source: one CSV per load (wafer_id, timestamp, label, f000 … f589).
# data/secom/secom.csv is built from the two UCI files by merge_secom.py.
SOURCES = {
    "data": DATA_DIR / "secom" / "secom.csv",
}
# Files chosen in the Ingest page are copied here, one folder per upload.
UPLOAD_DIR = DATA_DIR / "uploads"
# "Finalize cleaning & save" on the Data cleaning page writes the cleaned CSV here.
CLEANED_DIR = DATA_DIR / "cleaned"

# Cleaning rules. Every rule is learned on the training period only.
CLEANING = {
    "max_missing_frac": 0.50,   # drop a signal missing in more than half the wafers
    "min_std": 1e-8,            # drop constant / near-constant signals
    "drop_duplicates": True,    # drop signals identical to an earlier signal
    "clip": True,               # winsorise extreme values ...
    "clip_quantiles": (0.005, 0.995),  # ... to these training-period quantiles
    "impute_strategy": "median",       # fill remaining gaps: "median" or "mean"
}
# These are the defaults. The Data cleaning page runs cleaning with its own settings
# (stored in the cleaning_runs table); training and EDA use the latest run's settings.

# Validation: time-ordered holdout, the most recent wafers are the test set.
SPLIT = {"test_frac": 0.30}

CV = {
    "time": {"n_splits": 5},           # expanding-window TimeSeriesSplit
    "stratified": {"n_splits": 10},    # comparable with the UCI baseline
}

MODELS = {
    "dummy": {"label": "Dummy (prior)"},
    "logreg_l1": {"label": "Logistic regression (L1)", "C": 0.05},
    "pca_lda": {"label": "PCA → LDA", "n_components": 20},
    "shrink_lda": {"label": "Shrinkage LDA"},
    "pls_da": {"label": "PLS-DA", "n_components": 3},
    "random_forest": {"label": "Random forest", "n_estimators": 500, "min_samples_leaf": 3},
    "xgboost": {
        "label": "XGBoost",
        "n_estimators": 400,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.5,
    },
}

# Multivariate SPC (PCA monitor) settings.
MSPC = {"variance_target": 0.70, "alpha": 0.01}
