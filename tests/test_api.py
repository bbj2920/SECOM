"""End-to-end API test on the real SECOM files, using a temporary database."""
import io

import pytest

import config
from app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    if not config.SOURCES["data"].is_file():
        pytest.skip("SECOM data not present")
    tmp = tmp_path_factory.mktemp("run")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "ARTIFACT_DIR", tmp / "artifacts")   # keep test runs out of the real registry
        mp.setattr(config, "UPLOAD_DIR", tmp / "uploads")
        mp.setattr(config, "CLEANED_DIR", tmp / "cleaned")
        yield create_app(tmp / "test.db").test_client()


def test_flow(client):
    assert client.get("/api/data/summary").status_code == 409   # nothing ingested yet

    assert client.post("/api/ingest").status_code == 400        # no file chosen → no ingest
    r = client.post("/api/ingest", content_type="multipart/form-data",
                    data={"data": (io.BytesIO(config.SOURCES["data"].read_bytes()), "secom.csv")}).get_json()
    assert r["n_wafers"] == 1567 and r["n_features"] == 590 and r["n_fail"] == 104
    assert r["staged"] and client.get("/api/data/summary").status_code == 409   # staged, not saved yet
    assert client.post("/api/ingest/commit").status_code == 200

    s = client.get("/api/data/summary").get_json()
    assert s["split"]["train"]["n"] + s["split"]["test"]["n"] == 1567

    c = client.get("/api/cleaning").get_json()
    assert c["run"] is None and "before" not in c                    # nothing shown before Pre-clean
    assert client.post("/api/train", json={"model": "pls_da"}).status_code == 400   # not pre-cleaned
    r = client.post("/api/cleaning/run", json={"settings": c["settings"]}).get_json()["run"]
    assert r["summary"]["n_out"] < r["summary"]["n_in"]
    f = client.get("/api/cleaning/compare").get_json()
    assert set(f["figures"]) == {"waterfall", "missing_bar"} and f["default_signal"]

    # EDA & SPC analyse saved cleaned files only
    assert client.get("/api/stats/ranking?top=5").status_code == 400            # no file chosen
    fid = client.post("/api/cleaning/finalize", json={}).get_json()["saved_file"]["file_id"]
    src = f"src=cleaned:{fid}"
    top = client.get(f"/api/stats/ranking?top=5&{src}").get_json()["rows"][0]["feature"]
    for path in ("/api/eda/volcano", f"/api/eda/distribution?feature={top}",
                 "/api/eda/correlation?top=30", "/api/eda/pca"):
        sep = "&" if "?" in path else "?"
        assert client.get(path + sep + src).status_code == 200, path
    spc = client.get(f"/api/spc?feature={top}&{src}").get_json()
    assert spc["limits"]["ucl"] > spc["limits"]["lcl"]
    assert client.get(f"/api/spc?feature=nope&{src}").status_code == 400

    m = client.get(f"/api/mspc?{src}").get_json()
    assert m["stats"]["n_components"] > 0
    w = m["top_alarms"][0]["wafer_id"]
    assert client.get(f"/api/mspc/contrib/{w}?{src}").status_code == 200

    t = client.post("/api/train", json={"model": "pls_da"})
    assert t.status_code == 201
    run_id = t.get_json()["run_id"]
    d = client.get(f"/api/runs/{run_id}").get_json()
    assert {"confusion", "risk", "importance"} <= set(d["figures"])
    assert client.get(f"/api/runs/{run_id}/report").status_code == 200

    p = client.post("/api/predict", json={"run_id": run_id, "wafer_ids": ["W0001", "W0002"]}).get_json()
    assert len(p["predictions"]) == 2

    for page in ("/", "/cleaning", "/eda", "/models", "/vendor/plotly.js"):
        assert client.get(page).status_code == 200
    assert client.get("/quality").status_code == 301                   # old page name redirects
