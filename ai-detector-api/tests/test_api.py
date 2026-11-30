"""Run with:  pytest -v   (needs artifacts/ in place and internet on first run for distilbert-base-uncased)."""
import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # triggers lifespan -> loads model once
        yield c


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200 and "name" in r.json()


def test_health_model_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True, r.json()


@pytest.mark.parametrize("text", [
    "I wrote a short paragraph about my day and the books I read.",
    "In conclusion, technology plays a pivotal role in modern society, offering numerous benefits "
    "while also presenting significant challenges that must be carefully addressed.",
])
def test_predict_valid(client, text):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"HUMAN", "AI"}
    assert 0.0 <= body["confidence"] <= 1.0


@pytest.mark.parametrize("bad", ["", "   ", "\n\t "])
def test_predict_blank_rejected(client, bad):
    assert client.post("/predict", json={"text": bad}).status_code == 422


def test_predict_long_text(client):
    long_text = "Education shapes the future of every society. " * 600  # far beyond 512 tokens
    r = client.post("/predict", json={"text": long_text})
    assert r.status_code == 200 and r.json()["label"] in {"HUMAN", "AI"}
