"""Data cleaning page API: settings, manual runs, before/after views, training uses the run."""
import io
import json
import sqlite3

import pandas as pd
import pytest

import config
from app import create_app, services
from pipeline.clean import clean_steps, validate_settings


def test_validate_settings_defaults_and_errors():
    d = validate_settings(None)
    assert d["max_missing_frac"] == 0.5 and d["clip"] and d["impute_strategy"] == "median"
    for bad in ({"max_missing_frac": 1.5}, {"min_std": -1}, {"clip_quantiles": [0.9, 0.1]},
                {"impute_strategy": "mode"}, {"nope": 1}, {"min_std": "abc"}):
        with pytest.raises(ValueError):
            validate_settings(bad)


def test_clean_steps_follow_settings():
    names = lambda s, **kw: [n for n, _ in clean_steps(s, **kw)]
    assert names(None) == ["filter", "impute", "clip", "scale"]
    assert names({"clip": False}, scale=False) == ["filter", "impute"]
    assert clean_steps({"impute_strategy": "mean"})[1][1].strategy == "mean"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    if not config.SOURCES["data"].is_file():
        pytest.skip("SECOM data not present")
    tmp = tmp_path_factory.mktemp("clean")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "ARTIFACT_DIR", tmp / "artifacts")
        mp.setattr(config, "UPLOAD_DIR", tmp / "uploads")
        mp.setattr(config, "CLEANED_DIR", tmp / "cleaned")
        c = create_app(tmp / "test.db").test_client()
        c.post("/api/ingest", content_type="multipart/form-data",
               data={"data": (io.BytesIO(config.SOURCES["data"].read_bytes()), "secom.csv")})
        assert c.post("/api/ingest/commit").status_code == 200
        yield c


def test_cleaning_flow(client):
    s = client.get("/api/cleaning").get_json()
    assert s["run"] is None and s["n_selected"] == 590
    assert "before" not in s
    assert client.get("/api/cleaning/compare").status_code == 400          # not pre-cleaned yet

    assert client.post("/api/cleaning/run", json={"settings": {"max_missing_frac": 2}}).status_code == 400

    r1 = client.post("/api/cleaning/run", json={}).get_json()["run"]
    r2 = client.post("/api/cleaning/run",
                     json={"settings": {"max_missing_frac": 0.05, "clip": False}}).get_json()["run"]
    assert r2["id"] > r1["id"]
    assert r2["summary"]["n_out"] < r1["summary"]["n_out"]                  # stricter missing rule
    assert r2["summary"]["clipped"] == 0 and r1["summary"]["clipped"] > 0
    assert r1["summary"]["after"]["missing_values"] == 0
    assert r1["summary"]["before"]["constant"] == 116 and r1["summary"]["after"]["constant"] == 0
    assert client.get("/api/cleaning").get_json()["settings"]["max_missing_frac"] == 0.05

    t = client.post("/api/train", json={"model": "logreg_l1"}).get_json()
    run = next(x for x in client.get("/api/runs").get_json() if x["run_id"] == t["run_id"])
    assert client.get(f"/api/runs/{run['run_id']}").status_code == 200
    params = json.loads(sqlite3.connect(client.application.config["DB_PATH"]).execute(
        "SELECT params FROM runs WHERE run_id = ?", (t["run_id"],)).fetchone()[0])
    assert params["cleaning_run"] == r2["id"] and params["cleaning"]["clip"] is False


def test_cleaning_signal_views(client):
    client.post("/api/cleaning/run", json={})
    f = client.get("/api/cleaning/compare").get_json()
    assert set(f["figures"]) == {"waterfall", "missing_bar"}
    kept = f["default_signal"]
    k = client.get(f"/api/cleaning/signal?feature={kept}").get_json()
    assert k["dropped"] is None and len(k["trend"]["data"]) == 3     # raw, cleaned, filled
    dropped = next(d["feature"] for d in
                   client.get("/api/cleaning").get_json()["run"]["summary"]["dropped_list"])
    d = client.get(f"/api/cleaning/signal?feature={dropped}").get_json()
    fig = d["hist"]
    assert "dropped" in fig["layout"]["title"]["text"]
    assert client.get("/api/cleaning/signal?feature=nope").status_code == 400


def test_selection_change_is_flagged(client):
    client.post("/api/cleaning/run", json={})
    client.put("/api/features/selection", json={"features": ["f021", "f059", "f103"]})
    assert client.get("/api/cleaning").get_json()["run"]["selection_changed"]
    r = client.post("/api/cleaning/run", json={}).get_json()["run"]
    assert not r["selection_changed"] and r["summary"]["n_in"] == 3


def test_top_clipped_in_summary(client):
    s = client.post("/api/cleaning/run", json={}).get_json()["run"]["summary"]
    top = s["top_clipped"]
    assert 0 < len(top) <= 10 and top[0]["clipped"] >= top[-1]["clipped"]


def test_finalize_saves_cleaned_csv(client):
    client.put("/api/features/selection", json={"features": [f"f{i:03d}" for i in range(590)]})
    run = client.post("/api/cleaning/run", json={}).get_json()["run"]
    # settings edited after the pre-clean → refuse
    changed = {**run["settings"], "max_missing_frac": 0.2}
    assert client.post("/api/cleaning/finalize", json={"settings": changed}).status_code == 400

    r = client.post("/api/cleaning/finalize", json={"settings": run["settings"]})
    assert r.status_code == 201, r.get_json()
    saved = r.get_json()["saved_file"]
    path = config.CLEANED_DIR / saved["path"].split("/")[-1]
    assert path.is_file() and path.name.startswith("secom_cleaned_")
    assert saved["n_wafers"] == 1567 and saved["n_signals"] == run["summary"]["n_out"]
    assert client.get("/api/cleaning").get_json()["saved_file"]["file_id"] == saved["file_id"]

    out = pd.read_csv(path)
    assert list(out.columns[:3]) == ["wafer_id", "timestamp", "label"]
    assert out.iloc[:, 3:].isna().sum().sum() == 0                       # gaps filled
    assert set(out["label"]) == {-1, 1}

    # the cleaned file is a valid input: re-ingest keeps the fNNN names of the kept signals
    r = client.post("/api/ingest", content_type="multipart/form-data",
                    data={"data": (io.BytesIO(path.read_bytes()), path.name)})
    assert r.status_code == 200 and r.get_json()["n_features"] == saved["n_signals"]
    names = client.get("/api/features/selection?source=staged").get_json()["available"]
    assert names == list(out.columns[3:])
    client.delete("/api/ingest/stage")


def test_eda_on_cleaned_file(client):
    files = client.get("/api/cleaned-files").get_json()
    if not files:                                  # running on its own: save a cleaned file first
        client.put("/api/features/selection", json={"features": [f"f{i:03d}" for i in range(590)]})
        client.post("/api/cleaning/run", json={})
        client.post("/api/cleaning/finalize", json={})
        files = client.get("/api/cleaned-files").get_json()
    f = files[0]
    assert f["exists"] and f["n_fail"] == 104 and f["start"] == "2008-07-19" and f["settings"]
    src = f"src=cleaned:{f['file_id']}"

    rank = client.get(f"/api/stats/ranking?top=5&{src}").get_json()
    assert rank["n_wafers"] == 1567 and rank["n_tested"] <= f["n_signals"]
    top = rank["rows"][0]["feature"]
    for path in ("/api/eda/volcano", f"/api/eda/distribution?feature={top}",
                 "/api/eda/correlation?top=10", "/api/eda/pca", f"/api/spc?feature={top}", "/api/mspc"):
        r = client.get(path + ("&" if "?" in path else "?") + src)
        assert r.status_code == 200, (path, r.get_json())
    n = client.get(f"/api/eda/pca?{src}").get_json()["notes"]
    assert 0 < n["pc12"] < 1 and n["n_for_50"] <= n["n_for_70"] and len(n["components"]) == 3
    assert all(0.5 <= c["fail_auc"] <= 1 and -1 <= c["time_rho"] <= 1 for c in n["components"])
    m = client.get(f"/api/mspc?{src}").get_json()
    assert m["stats"]["n_signals"] <= f["n_signals"]

    assert client.get("/api/stats/ranking?src=cleaned:99999").status_code == 400

    # a file edited after it was saved is refused (hash check)
    path = config.CLEANED_DIR / f["name"]
    original = path.read_bytes()
    try:
        path.write_bytes(original.replace(b"W0001", b"W9999", 1))
        services._file_cache.clear()
        r = client.get(f"/api/stats/ranking?{src}")
        assert r.status_code == 400 and "changed since it was saved" in r.get_json()["error"]
    finally:
        path.write_bytes(original)
