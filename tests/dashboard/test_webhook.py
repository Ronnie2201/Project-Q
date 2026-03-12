import pytest
from dashboard.webhook.app import app as flask_app

@pytest.fixture
def client():
    with flask_app.test_client() as client:
        yield client

def test_webhook_post_valid(client):
    data = {"event": "trade_executed", "details": {"symbol": "AAPL", "qty": 10}}
    response = client.post("/webhook", json=data)
    assert response.status_code == 200
    assert response.json["status"] == "success"

def test_webhook_post_invalid_content_type(client):
    response = client.post("/webhook", data="not json", content_type="text/plain")
    assert response.status_code == 400

def test_webhook_post_missing_event_key(client):
    data = {"detail": "missing event"}
    response = client.post("/webhook", json=data)
    assert response.status_code == 400
