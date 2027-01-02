import pytest
from fastapi.testclient import TestClient

from infra.config import Settings
from main import create_app


@pytest.fixture()
def client(tmp_path):
    settings = Settings(
        llm_base_url="http://localhost/v1",
        llm_api_key="",
        llm_model="test-model",
        db_path=str(tmp_path / "test.db"),
        max_agent_steps=3,
    )
    return TestClient(create_app(settings))


def test_health_reports_not_configured(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is False
    assert body["model"] == "test-model"


def test_chat_without_api_key_returns_502(client):
    response = client.post("/api/chat", json={"message": "来一杯美式"})
    assert response.status_code == 502
    assert "ORDER_AGENT_LLM_API_KEY" in response.json()["detail"]


def test_chat_rejects_empty_message(client):
    response = client.post("/api/chat", json={"message": ""})
    assert response.status_code == 422
