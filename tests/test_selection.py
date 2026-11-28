"""In-pipeline signal selection: top-N ranked signals and skipping correlated ones."""
import io
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

import config
from app import create_app
from pipeline import models
from pipeline.selection import SignalSelector, validate_selection


@pytest.fixture
def toy():
    """f0 separates pass/fail strongly, f1 is a near copy of f0, f2 weakly, f3 is noise."""
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(150), np.ones(50)].astype(int)
    f0 = y * 2.0 + rng.normal(0, 1, len(y))
    X = pd.DataFrame({"f0": f0, "f1": f0 + rng.normal(0, 0.05, len(y)),
                      "f2": y * 0.6 + rng.normal(0, 1, len(y)), "f3": rng.normal(0, 1, len(y))})
    return X, pd.Series(y)


def test_top_n_keeps_best_ranked(toy):
    X, y = toy
    s = SignalSelector(top_n=2).fit(X, y)
    assert set(s.keep_) == {"f0", "f1"} and list(s.transform(X).columns) == s.keep_


def test_max_corr_skips_redundant_copy(toy):
    X, y = toy
    s = SignalSelector(top_n=2, max_corr=0.9).fit(X, y)
    assert s.keep_[0] in {"f0", "f1"} and "f2" in s.keep_      # the copy is skipped, f2 moves up
    assert len(s.keep_) == 2 and len(s.skipped_corr_) == 1
    assert list(s.get_feature_names_out()) == s.keep_


def test_validate_selection():
    assert validate_selection(None) == {"top_n": None, "max_corr": None}
    assert validate_selection({"top_n": "40", "max_corr": "0.9"}) == {"top_n": 40, "max_corr": 0.9}
    for bad in ({"top_n": 0}, {"top_n": "x"}, {"max_corr": 1.0}, {"max_corr": 0}, {"k": 1}):
        with pytest.raises(ValueError):
            validate_selection(bad)


def test_selector_sits_inside_the_model_pipeline():
    y = np.r_[np.zeros(30), np.ones(10)]
    est = models.build("logreg_l1", y, selection={"top_n": 5, "max_corr": 0.9})
    names = [n for n, _ in est.estimator.steps]                # unfitted pipeline inside the tuner
    assert names[:2] == ["filter", "select"]                   # refit with every fit / CV fold
    assert "select" not in [n for n, _ in models.build("logreg_l1", y).estimator.steps]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    if not config.SOURCES["data"].is_file():
        pytest.skip("SECOM data not present")
    tmp = tmp_path_factory.mktemp("sel")
    with pytest.MonkeyPatch.context() as mp:
        for name in ("ARTIFACT_DIR", "UPLOAD_DIR", "CLEANED_DIR"):
            mp.setattr(config, name, tmp / name.lower())
        c = create_app(tmp / "test.db").test_client()
        c.post("/api/ingest", content_type="multipart/form-data",
               data={"data": (io.BytesIO(config.SOURCES["data"].read_bytes()), "secom.csv")})
        c.post("/api/ingest/commit")
        c.post("/api/cleaning/run", json={})
        yield c


def test_train_with_selection(client):
    r = client.post("/api/train", json={"model": "logreg_l1",
                                        "selection": {"top_n": 40, "max_corr": 0.9}})
    assert r.status_code == 201, r.get_json()
    sel = r.get_json()["selection"]
    assert sel["top_n"] == 40 and sel["n_used"] == 40 and sel["n_skipped_corr"] > 0
    params = json.loads(sqlite3.connect(client.application.config["DB_PATH"]).execute(
        "SELECT params FROM runs WHERE run_id = ?", (r.get_json()["run_id"],)).fetchone()[0])
    assert len(params["selection"]["used"]) == 40
    listed = next(x for x in client.get("/api/runs").get_json() if x["run_id"] == r.get_json()["run_id"])
    assert listed["selection"]["n_used"] == 40 and "used" not in listed["selection"]
    assert listed["n_signals"] == 40          # the registry shows signals that reach the model
    # importance is reported on the selected signals only
    imp = r.get_json()["top_signals"]
    assert imp and {s["feature"] for s in imp} <= set(params["selection"]["used"])


def test_train_selection_validation(client):
    r = client.post("/api/train", json={"model": "logreg_l1", "selection": {"top_n": 0}})
    assert r.status_code == 400 and "top N" in r.get_json()["error"]


def test_delete_run(client):
    run_id = client.post("/api/train", json={"model": "dummy"}).get_json()["run_id"]
    folder = config.ARTIFACT_DIR / "runs" / run_id
    assert folder.is_dir()
    assert any(r["run_id"] == run_id for r in client.get("/api/runs").get_json())

    assert client.delete(f"/api/runs/{run_id}").status_code == 200
    assert not folder.exists()
    assert all(r["run_id"] != run_id for r in client.get("/api/runs").get_json())
    assert client.get(f"/api/runs/{run_id}").status_code == 400
    n = sqlite3.connect(client.application.config["DB_PATH"]).execute(
        "SELECT COUNT(*) FROM predictions WHERE run_id = ?", (run_id,)).fetchone()[0]
    assert n == 0
    assert client.delete(f"/api/runs/{run_id}").status_code == 400          # already gone
    compare = client.get("/api/runs/compare").get_json()
    assert all(r["run_id"] != run_id for r in compare["rows"])


def test_compare_selected_runs(client):
    a = client.post("/api/train", json={"model": "dummy"}).get_json()["run_id"]
    b = client.post("/api/train", json={"model": "logreg_l1",
                                        "selection": {"top_n": 10}}).get_json()["run_id"]
    c = client.post("/api/train", json={"model": "logreg_l1"}).get_json()["run_id"]
    r = client.get(f"/api/runs/compare?runs={c},{a},nope,{b}").get_json()
    assert [x["run_id"] for x in r["rows"]] == [c, a, b]           # order kept, unknown skipped
    labels = [x["label"] for x in r["rows"]]
    assert len(set(labels)) == 3 and "top 10" in labels[2]         # same model, distinct names
    only = client.get(f"/api/runs/compare?runs={b}").get_json()
    assert [x["run_id"] for x in only["rows"]] == [b]
    assert client.get("/api/runs/compare?runs=nope").get_json()["rows"] == []
