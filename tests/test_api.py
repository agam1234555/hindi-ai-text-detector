import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import main  # noqa: E402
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


def test_batch_gives_the_same_result_as_one_text_at_a_time(client):
    lines = ["Yaar kal ka plan kya hai? Please confirm kar do.", "कल का प्लान रद्द हो गया है।", "@someone",
             "The plan for tomorrow is cancelled.", "kya hua"]
    rows = client.post("/api/batch", files={"file": ("a.txt", "\n".join(lines).encode(), "text/plain")}).json()["rows"]
    assert [r["id"] for r in rows] == [1, 2, 4, 5]
    assert {r["language"] for r in rows} == {"Hinglish", "Hindi", "English"}
    for r in rows:
        assert r["text"] == lines[r["id"] - 1]
        one = client.post("/api/analyze", json={"text": r["text"]}).json()
        assert (r["language"], r["verdict"], r["cmi"]) == (one["lang_name"], one["verdict"], one["codemix"]["cmi"])
        assert r["p_ai"] == pytest.approx(one["p_ai"], abs=1e-4)
        assert r["warning"] == " ".join(one["warnings"])


def test_batch_is_scored_off_the_event_loop(client, monkeypatch):
    threads, real = [], main.score_batch

    def spy(*args):
        threads.append(threading.current_thread().name)
        return real(*args)

    monkeypatch.setattr(main, "score_batch", spy)
    assert client.post("/api/batch", files={"file": ("a.txt", "kya hua bhai", "text/plain")}).status_code == 200
    assert len(threads) == 1 and threads[0].startswith("AnyIO worker thread")


@pytest.mark.parametrize("text,lang", [("Yaar kal ka plan kya hai? Mujhe batao.", "hinglish"), ("कल का प्लान रद्द हो गया है।", "hi"),
                                       ("The plan for tomorrow is cancelled.", "en")])
def test_language_is_detected_and_can_be_chosen(client, text, lang):
    r = client.post("/api/analyze", json={"text": text}).json()
    assert (r["lang"], r["lang_auto"]) == (lang, True) and r["lang_name"]
    r = client.post("/api/analyze", json={"text": text, "lang": "en"}).json()
    assert (r["lang"], r["lang_auto"]) == ("en", False)


def test_every_language_has_results(client):
    assert {x["key"] for x in client.get("/api/languages").json()} == {"hinglish", "hi", "en"}
    for lang in ("hinglish", "hi", "en"):
        assert client.get("/api/metrics", params={"lang": lang}).json()["main"]
        assert client.get("/api/attacks", params={"lang": lang}).json()
    assert client.get("/api/router").json()["sets"]
