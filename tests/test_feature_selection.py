"""Data description + feature selection on the real SECOM file, using a temporary database."""
import io

import pytest

import config
from app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    if not config.SOURCES["data"].is_file():
        pytest.skip("SECOM data not present")
    tmp = tmp_path_factory.mktemp("sel")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "ARTIFACT_DIR", tmp / "artifacts")
        mp.setattr(config, "UPLOAD_DIR", tmp / "uploads")
        c = create_app(tmp / "test.db").test_client()
        r = c.post("/api/ingest", content_type="multipart/form-data",
                   data={"data": (io.BytesIO(config.SOURCES["data"].read_bytes()), "secom.csv")})
        assert r.status_code == 200
        assert c.post("/api/ingest/commit").status_code == 200
        assert c.post("/api/cleaning/run", json={}).status_code == 201     # defaults
        yield c


def test_describe(client):
    d = client.get("/api/data/describe").get_json()
    assert len(d) == 590
    row = d[0]
    assert set(row) == {"feature", "count", "missing_pct", "n_unique", "mean", "std",
                        "min", "q25", "q50", "q75", "max"}
    assert sum(r["n_unique"] <= 1 for r in d) == 116
    assert all(0 <= r["missing_pct"] <= 100 for r in d)


def test_selection_defaults_to_all_and_round_trips(client):
    s = client.get("/api/features/selection").get_json()
    assert s["all"] and len(s["selected"]) == len(s["available"]) == 590

    r = client.put("/api/features/selection", json={"features": ["f059", "f021", "f103"]})
    assert r.status_code == 200
    assert r.get_json()["selected"] == ["f021", "f059", "f103"]          # file order
    assert not client.get("/api/features/selection").get_json()["all"]

    assert client.put("/api/features/selection", json={"features": []}).status_code == 400
    assert client.put("/api/features/selection", json={"features": ["nope"]}).status_code == 400


@pytest.mark.parametrize("model", ["pca_lda", "pls_da", "logreg_l1"])
def test_training_uses_selection(client, model):
    feats = ["f021", "f059", "f103"]          # fewer than PCA → LDA's 20 components
    client.put("/api/features/selection", json={"features": feats})
    r = client.post("/api/train", json={"model": model})
    assert r.status_code == 201, r.get_json()
    assert r.get_json()["n_signals"] == 3
    run = next(x for x in client.get("/api/runs").get_json() if x["run_id"] == r.get_json()["run_id"])
    assert run["n_signals"] == 3


def test_training_fails_cleanly_when_cleaning_removes_everything(client):
    const = [x["feature"] for x in client.get("/api/data/describe").get_json() if x["n_unique"] <= 1][:3]
    client.put("/api/features/selection", json={"features": const})
    r = client.post("/api/train", json={"model": "logreg_l1"})
    assert r.status_code == 400 and "selected signals" in r.get_json()["error"]


@pytest.mark.parametrize("kind, vars_, opts", [
    ("trend", "f059,f021", "&split=1&smooth=1"),
    ("distribution", "f059", "&log=1"),
    ("scatter", "f059,f021", ""),
    ("matrix", "f059,f021,f103", ""),
    ("correlation", "f059,f021,f103,f033", ""),
])
def test_inspect_plots(client, kind, vars_, opts):
    r = client.get(f"/api/inspect?kind={kind}&vars={vars_}{opts}")
    assert r.status_code == 200, r.get_json()
    fig = r.get_json()["figure"]
    assert fig["data"] and fig["layout"]


@pytest.mark.parametrize("query, msg", [
    ("kind=scatter&vars=f059", "exactly 2"),
    ("kind=trend&vars=", "1 to 6"),
    ("kind=trend&vars=nope", "unknown signal"),
    ("kind=pie&vars=f059", "kind must be"),
])
def test_inspect_rejects_bad_requests(client, query, msg):
    r = client.get(f"/api/inspect?{query}")
    assert r.status_code == 400 and msg in r.get_json()["error"]
