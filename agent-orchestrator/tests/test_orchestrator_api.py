import pytest
from fastapi.testclient import TestClient

import main
from agents.graph import build_graph, run_pipeline
from clients.llm_client import LLMError
from test_agents import fake_llm, fake_search

# Format exact envoyé par l'api-gateway (champs de l'audio-engine inclus)
PAYLOAD = {
    "prediction": {
        "label": "abnormal",
        "probability_abnormal": 0.87,
        "model_name": "heart-sound-classifier",
        "version": "3",
        "model_type": "cnn",
        "run_id": "abc123",
    },
    "patient": "Homme, 67 ans, dyspnée d'effort",
}


@pytest.fixture(autouse=True)
def no_mlflow(monkeypatch):
    monkeypatch.setenv("ENABLE_MLFLOW", "0")


@pytest.fixture
def client():
    return TestClient(main.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "agent-orchestrator"


def test_report_nominal(client, monkeypatch):
    graph = build_graph(llm=fake_llm, search=fake_search)
    monkeypatch.setattr(main, "run_pipeline", lambda req: run_pipeline(req, graph=graph))
    response = client.post("/report", json=PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["audit"]["verdict"] == "approved"
    assert body["cardiologist"]["citations"][0]["source"] == "ESC 2022"


def test_report_returns_502_when_llm_down(client, monkeypatch):
    def boom(req):
        raise LLMError("llm-server injoignable")

    monkeypatch.setattr(main, "run_pipeline", boom)
    response = client.post("/report", json=PAYLOAD)
    assert response.status_code == 502


def test_report_rejects_invalid_probability(client):
    bad = {"prediction": {"label": "abnormal", "probability_abnormal": 2}}
    assert client.post("/report", json=bad).status_code == 422