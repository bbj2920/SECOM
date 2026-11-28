"""SQLite storage: raw data, ingest log and the run registry."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS ingest_log (
    ingest_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ingested_at   TEXT NOT NULL,
    data_hash     TEXT NOT NULL,
    n_wafers      INTEGER NOT NULL,
    n_features    INTEGER NOT NULL,
    sources       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stage_meta (
    staged_at     TEXT NOT NULL,
    data_hash     TEXT NOT NULL,
    n_wafers      INTEGER NOT NULL,
    n_features    INTEGER NOT NULL,
    sources       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cleaning_runs (
    cleaning_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    data_hash     TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    settings      TEXT NOT NULL,
    selection_key TEXT NOT NULL,
    summary       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cleaned_files (
    file_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    cleaning_id   INTEGER NOT NULL REFERENCES cleaning_runs(cleaning_id),
    data_hash     TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    path          TEXT NOT NULL,
    file_hash     TEXT NOT NULL,
    n_wafers      INTEGER NOT NULL,
    n_signals     INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS feature_selection (
    data_hash     TEXT PRIMARY KEY,
    features      TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    model         TEXT NOT NULL,
    params        TEXT NOT NULL,
    data_hash     TEXT NOT NULL,
    split         TEXT NOT NULL,
    n_train       INTEGER NOT NULL,
    n_test        INTEGER NOT NULL,
    threshold     REAL,
    metrics       TEXT NOT NULL,
    cv_metrics    TEXT,
    fit_seconds   REAL,
    artifact_dir  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    run_id    TEXT NOT NULL REFERENCES runs(run_id),
    wafer_id  TEXT NOT NULL,
    score     REAL NOT NULL,
    pred      INTEGER NOT NULL,
    fail      INTEGER NOT NULL,
    PRIMARY KEY (run_id, wafer_id)
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)   # wait for a concurrent reader instead of failing at 5 s
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(ingest_log)")}
    if "checks" in cols:                      # databases created before reconciliation was removed
        conn.execute("ALTER TABLE ingest_log DROP COLUMN checks")
        conn.commit()
    return conn


def latest_ingest(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute(
        "SELECT * FROM ingest_log ORDER BY ingest_id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    out = dict(row)
    out["sources"] = json.loads(out["sources"])
    return out


def get_selection(conn: sqlite3.Connection, data_hash: str) -> list[str] | None:
    """Signals chosen for model training on this data version; None = all signals."""
    row = conn.execute("SELECT features FROM feature_selection WHERE data_hash = ?",
                       (data_hash,)).fetchone()
    return json.loads(row["features"]) if row else None


def set_selection(conn: sqlite3.Connection, data_hash: str, features: list[str] | None) -> None:
    if features is None:
        conn.execute("DELETE FROM feature_selection WHERE data_hash = ?", (data_hash,))
    else:
        conn.execute(
            "INSERT OR REPLACE INTO feature_selection VALUES (?, ?, ?)",
            (data_hash, json.dumps(features),
             datetime.now(timezone.utc).isoformat(timespec="seconds")))
    conn.commit()


def add_cleaning_run(conn: sqlite3.Connection, data_hash: str, settings: dict,
                     selection_key: str, summary: dict) -> int:
    cur = conn.execute(
        "INSERT INTO cleaning_runs (data_hash, created_at, settings, selection_key, summary)"
        " VALUES (?, ?, ?, ?, ?)",
        (data_hash, datetime.now(timezone.utc).isoformat(timespec="seconds"),
         json.dumps(settings), selection_key, json.dumps(summary)))
    conn.commit()
    return cur.lastrowid


def latest_cleaning_run(conn: sqlite3.Connection, data_hash: str) -> dict | None:
    """The cleaning settings in force for this data version (None = cleaning not run yet)."""
    row = conn.execute("SELECT * FROM cleaning_runs WHERE data_hash = ? ORDER BY cleaning_id DESC"
                       " LIMIT 1", (data_hash,)).fetchone()
    if row is None:
        return None
    out = dict(row)
    out["settings"] = json.loads(out["settings"])
    out["summary"] = json.loads(out["summary"])
    return out


def add_cleaned_file(conn: sqlite3.Connection, cleaning_id: int, data_hash: str, path: str,
                     file_hash: str, n_wafers: int, n_signals: int) -> None:
    conn.execute(
        "INSERT INTO cleaned_files (cleaning_id, data_hash, created_at, path, file_hash, n_wafers,"
        " n_signals) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (cleaning_id, data_hash, datetime.now(timezone.utc).isoformat(timespec="seconds"), path,
         file_hash, n_wafers, n_signals))
    conn.commit()


def list_cleaned_files(conn: sqlite3.Connection) -> list[dict]:
    """Every saved cleaned file, newest first, with the settings of the pre-clean behind it."""
    rows = conn.execute(
        "SELECT f.*, c.settings FROM cleaned_files f "
        "LEFT JOIN cleaning_runs c ON c.cleaning_id = f.cleaning_id ORDER BY f.file_id DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["settings"] = json.loads(d["settings"]) if d["settings"] else None
        out.append(d)
    return out


def get_cleaned_file(conn: sqlite3.Connection, file_id: int) -> dict | None:
    return next((f for f in list_cleaned_files(conn) if f["file_id"] == file_id), None)


def source_name(conn: sqlite3.Connection, data_hash: str) -> str | None:
    """Original file name of the ingest that produced this data version."""
    row = conn.execute("SELECT sources FROM ingest_log WHERE data_hash = ? ORDER BY ingest_id DESC"
                       " LIMIT 1", (data_hash,)).fetchone()
    if row is None:
        return None
    path = next(iter(json.loads(row["sources"]).values()), "")
    return Path(path).name.split("__", 1)[-1]


def latest_cleaned_file(conn: sqlite3.Connection, data_hash: str) -> dict | None:
    row = conn.execute("SELECT * FROM cleaned_files WHERE data_hash = ? ORDER BY file_id DESC"
                       " LIMIT 1", (data_hash,)).fetchone()
    return dict(row) if row else None


def list_runs(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["params"] = json.loads(d["params"])
        d["metrics"] = json.loads(d["metrics"])
        d["cv_metrics"] = json.loads(d["cv_metrics"]) if d["cv_metrics"] else None
        out.append(d)
    return out


def delete_run(conn: sqlite3.Connection, run_id: str) -> None:
    conn.execute("DELETE FROM predictions WHERE run_id = ?", (run_id,))
    conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: str) -> dict | None:
    return next((r for r in list_runs(conn) if r["run_id"] == run_id), None)
