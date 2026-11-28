"""Glue between Flask and the pipeline: DB connection per request, and a
cache of the dataset and expensive analyses keyed by the ingested data hash
(a re-ingest invalidates everything automatically)."""
import json
import math
import threading

import numpy as np
from flask import current_app, g

from pipeline import db, ingest


class NotIngested(Exception):
    pass


class NotStaged(Exception):
    pass


class BadRequest(Exception):
    pass


_lock = threading.RLock()  # re-entrant: a cached analysis may itself call dataset()
_cache: dict = {}


def conn():
    if "conn" not in g:
        g.conn = db.connect(current_app.config["DB_PATH"])
    return g.conn


def close_conn(exc=None):
    c = g.pop("conn", None)
    if c is not None:
        c.close()


def data_hash() -> str:
    ing = db.latest_ingest(conn())
    if ing is None:
        raise NotIngested()
    return ing["data_hash"]


def stage_hash() -> str:
    st = ingest.staged(conn())
    if st is None:
        raise NotStaged()
    return st["data_hash"]


def source_hash(staged: bool = False) -> str:
    return stage_hash() if staged else data_hash()


def cached(name: str, fn, staged: bool = False):
    """Memoise fn() per data version (file hash). The saved data and a file loaded for
    review each have their own slot; slots for data that is neither are dropped."""
    h = source_hash(staged)
    with _lock:
        if h not in _cache:
            live = {x["data_hash"] for x in (db.latest_ingest(conn()), ingest.staged(conn())) if x}
            for k in [k for k in _cache if k not in live]:
                del _cache[k]
            _cache[h] = {}
        slot = _cache[h]
        if name not in slot:
            slot[name] = fn()
        return slot[name]


_file_cache: dict = {}       # cleaned files opened on the EDA page, keyed by file sha256
_FILE_CACHE_MAX = 3


def cached_file(file_hash: str, name: str, fn):
    """Memoise fn() per cleaned file (a file's hash never changes, so no invalidation)."""
    with _lock:
        if file_hash not in _file_cache:
            while len(_file_cache) >= _FILE_CACHE_MAX:
                _file_cache.pop(next(iter(_file_cache)))
            _file_cache[file_hash] = {}
        slot = _file_cache[file_hash]
        if name not in slot:
            slot[name] = fn()
        return slot[name]


def dataset(staged: bool = False):
    """The saved dataset, or (staged=True) the file loaded for review."""
    return cached("df", lambda: ingest.load(conn(), staged=staged), staged)


def reset_cache():
    with _lock:
        _cache.clear()


def fig(f) -> dict:
    """Plotly figure → plain dict (via plotly's own JSON encoder)."""
    return json.loads(f.to_json())


def clean_json(o):
    """Recursively replace NaN/inf (invalid JSON) with None and numpy scalars with Python ones."""
    if isinstance(o, dict):
        return {k: clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o
