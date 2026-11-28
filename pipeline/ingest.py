"""Ingestion: parse the merged wafer CSV, validate it, load SQLite.

Traceability keys: wafer_id (one production entity; assigned in file order if
the file has none) and timestamp (test time).
"""
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ID_COLS = ["wafer_id", "timestamp", "fail"]


class IngestError(Exception):
    pass


def feature_names(n: int) -> list[str]:
    return [f"f{i:03d}" for i in range(n)]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLS]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    """Read one merged CSV: timestamp, label (-1 pass / 1 fail), optional wafer_id,
    and every other column a numeric signal (fNNN names kept, others renamed f000, f001, …)."""
    raw = pd.read_csv(path)
    missing = {"timestamp", "label"} - set(raw.columns)
    if missing:
        raise IngestError(f"missing column(s): {', '.join(sorted(missing))}")
    labels = set(raw["label"].unique())
    if not labels <= {-1, 1}:
        raise IngestError(f"label must be -1 (pass) or 1 (fail); found {sorted(map(str, labels - {-1, 1}))[:5]}")
    try:
        ts = pd.to_datetime(raw["timestamp"], format="ISO8601")
    except (ValueError, TypeError) as e:
        raise IngestError(f"timestamp is not YYYY-MM-DD HH:MM:SS: {e}") from e
    wafer_id = (raw["wafer_id"].astype(str) if "wafer_id" in raw
                else pd.Series([f"W{i:04d}" for i in range(1, len(raw) + 1)]))
    if wafer_id.duplicated().any():
        raise IngestError(f"duplicate wafer_id, e.g. {wafer_id[wafer_id.duplicated()].iloc[0]}")
    X = raw.drop(columns=[c for c in ("wafer_id", "timestamp", "label") if c in raw])
    if X.shape[1] == 0:
        raise IngestError("no signal columns")
    bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise IngestError(f"non-numeric signal column(s): {', '.join(map(str, bad[:5]))}")
    # Keep fNNN names (e.g. a cleaned file with some signals dropped) so signals stay traceable;
    # any other headers are renamed f000, f001, … by position.
    if not all(re.fullmatch(r"f\d{3}", str(c)) for c in X.columns):
        X.columns = feature_names(X.shape[1])
    ids = pd.DataFrame({"wafer_id": wafer_id, "timestamp": ts,
                        "fail": (raw["label"] == 1).astype(int)})
    return pd.concat([ids, X.astype(float)], axis=1)


STAGE = "stage_"   # table prefix for a file loaded for review but not yet saved


def _write_tables(conn: sqlite3.Connection, df: pd.DataFrame, prefix: str = "") -> None:
    wafers = df[ID_COLS].copy()
    wafers["timestamp"] = wafers["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    wafers.to_sql(f"{prefix}wafers", conn, if_exists="replace", index=False)
    df[["wafer_id"] + feature_columns(df)].to_sql(
        f"{prefix}measurements", conn, if_exists="replace", index=False, chunksize=200)
    conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS ix_{prefix}wafers ON {prefix}wafers(wafer_id)")
    conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS ix_{prefix}meas ON {prefix}measurements(wafer_id)")


def _counts(df: pd.DataFrame, data_hash: str) -> dict:
    return {"data_hash": data_hash, "n_wafers": len(df),
            "n_features": len(feature_columns(df)), "n_fail": int(df["fail"].sum())}


def save(conn: sqlite3.Connection, df: pd.DataFrame, data_hash: str, sources: dict) -> None:
    """Make df the active dataset and log the ingest."""
    _write_tables(conn, df)
    conn.execute(
        "INSERT INTO ingest_log (ingested_at, data_hash, n_wafers, n_features, sources)"
        " VALUES (?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), data_hash, len(df),
         len(feature_columns(df)), json.dumps({k: str(v) for k, v in sources.items()})),
    )
    conn.commit()


def stage(conn: sqlite3.Connection, sources: dict) -> dict:
    """Parse + validate a file and load it into the staging tables for review.
    The active dataset (and every page that uses it) is untouched until commit()."""
    df = read_csv(sources["data"])
    data_hash = file_hash(sources["data"])
    _write_tables(conn, df, STAGE)
    conn.execute("DELETE FROM stage_meta")
    conn.execute(
        "INSERT INTO stage_meta (staged_at, data_hash, n_wafers, n_features, sources)"
        " VALUES (?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), data_hash, len(df),
         len(feature_columns(df)), json.dumps({k: str(v) for k, v in sources.items()})),
    )
    conn.commit()
    return _counts(df, data_hash)


def staged(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute("SELECT * FROM stage_meta").fetchone()
    if row is None:
        return None
    out = dict(row)
    out["sources"] = json.loads(out["sources"])
    return out


def commit(conn: sqlite3.Connection) -> dict:
    """Save the reviewed (staged) file as the active dataset."""
    meta = staged(conn)
    if meta is None:
        raise IngestError("no file is loaded for review")
    df = load(conn, staged=True)
    save(conn, df, meta["data_hash"], meta["sources"])
    discard(conn)
    return _counts(df, meta["data_hash"])


def discard(conn: sqlite3.Connection) -> None:
    conn.execute(f"DROP TABLE IF EXISTS {STAGE}wafers")
    conn.execute(f"DROP TABLE IF EXISTS {STAGE}measurements")
    conn.execute("DELETE FROM stage_meta")
    conn.commit()


def run(conn: sqlite3.Connection, sources: dict) -> dict:
    """Stage and commit in one go (CLI: no review step)."""
    stage(conn, sources)
    return commit(conn)


def load(conn: sqlite3.Connection, staged: bool = False) -> pd.DataFrame:
    """Read the integrated table back (wafers ⨝ measurements), ordered by time.
    staged=True reads the file loaded for review instead of the active dataset."""
    p = STAGE if staged else ""
    df = pd.read_sql(
        f"SELECT w.wafer_id, w.timestamp, w.fail, m.* FROM {p}wafers w "
        f"JOIN {p}measurements m ON m.wafer_id = w.wafer_id ORDER BY w.timestamp, w.wafer_id",
        conn,
    )
    df = df.loc[:, ~df.columns.duplicated()]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    feats = feature_columns(df)
    df[feats] = df[feats].astype(float)
    return df.reset_index(drop=True)
