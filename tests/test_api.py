import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_analyze(client):
    r = client.post("/api/analyze", json={"text": "Yaar kal ka plan kya hai? Please confirm kar do."})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] in ("AI", "Human", "Uncertain") and 0 <= body["p_ai"] <= 1
    assert len(body["sentences"]) == 2


@pytest.mark.parametrize("text", ["", "   ", "@someone"])
def test_empty_text_is_rejected(client, text):
    assert client.post("/api/analyze", json={"text": text}).status_code == 400


def test_attack_returns_both_scores(client):
    r = client.post("/api/attack", json={"text": "Mujhe nahi pata yaar, please message karo.", "attack": "humanise"}).json()
    assert r["original"] != r["edited"] and {"before", "after", "baseline_before"} <= r.keys()
    assert client.post("/api/attack", json={"text": "kya", "attack": "nope"}).status_code == 400


def test_batch_reads_the_text_column(client):
    csv = "id,text\n1,\"kya hua, bhai\"\n2,sab theek hai yaar\n"
    r = client.post("/api/batch", files={"file": ("a.csv", csv, "text/csv")}).json()
    assert [x["text"] for x in r["rows"]] == ["kya hua, bhai", "sab theek hai yaar"]
    assert sum(r["summary"].values()) == r["n"] == 2
