"""Ingest from a file chosen in the UI (multipart upload), using a temporary database."""
import io

import pytest

import config
from app import create_app

GOOD = b"wafer_id,timestamp,label,a,b\nW1,2008-07-19 11:55:00,-1,1.5,\nW2,2008-07-19 12:32:00,1,2.0,3\n"


@pytest.fixture
def client(tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "ARTIFACT_DIR", tmp_path / "artifacts")
        mp.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
        yield create_app(tmp_path / "test.db").test_client()


def _post(client, content, name="wafers.csv"):
    return client.post("/api/ingest", content_type="multipart/form-data",
                       data={"data": (io.BytesIO(content), name)})


def test_upload_ingest(client):
    r = _post(client, GOOD, "my wafers.csv")
    assert r.status_code == 200, r.get_json()
    j = r.get_json()
    assert (j["n_wafers"], j["n_features"], j["n_fail"]) == (2, 2, 1)
    assert j["sources"] == {"data": "my_wafers.csv"}
    h = client.get("/api/health").get_json()
    assert h["staged"] and not h["ingested"]                  # loaded for review only

    # review the staged file, then finish ingestion
    s = client.get("/api/data/summary?source=staged").get_json()
    assert s["staged"] and s["n_wafers"] == 2 and s["ingest"]["sources"] == {"data": "my_wafers.csv"}
    assert len(client.get("/api/data/describe?source=staged").get_json()) == 2
    assert client.get("/api/data/summary").status_code == 409  # nothing saved yet
    c = client.post("/api/ingest/commit")
    assert c.status_code == 200 and c.get_json()["n_wafers"] == 2
    h = client.get("/api/health").get_json()
    assert h["ingested"] and not h["staged"]
    assert client.get("/api/data/summary").get_json()["n_wafers"] == 2
    assert client.post("/api/ingest/commit").status_code == 400   # nothing left to commit


def test_discard_keeps_saved_data(client):
    _post(client, GOOD); client.post("/api/ingest/commit")
    other = GOOD.replace(b"W2,2008-07-19 12:32:00,1", b"W2,2008-07-19 12:32:00,-1") + \
        b"W3,2008-07-20 09:00:00,1,4.0,5\n"
    _post(client, other)
    assert client.get("/api/data/summary?source=staged").get_json()["n_wafers"] == 3
    assert client.delete("/api/ingest/stage").status_code == 200
    assert not client.get("/api/health").get_json()["staged"]
    assert client.get("/api/data/summary").get_json()["n_wafers"] == 2      # saved data untouched
    assert client.get("/api/data/summary?source=staged").status_code == 409


@pytest.mark.parametrize("content, msg", [
    (b"wafer_id,label,a\nW1,1,2\n", "missing column"),
    (b"timestamp,label,a\n2008-07-19 11:55:00,0,2\n", "label must be"),
    (b"timestamp,label,a\nnot-a-date,1,2\n", "timestamp"),
    (b"wafer_id,timestamp,label,a\nW1,2008-07-19,1,2\nW1,2008-07-20,1,3\n", "duplicate wafer_id"),
    (b"timestamp,label,a\n2008-07-19,1,abc\n", "non-numeric"),
])
def test_upload_bad_file(client, content, msg):
    r = _post(client, content)
    assert r.status_code == 400 and msg in r.get_json()["error"]
