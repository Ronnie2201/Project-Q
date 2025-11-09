import json
import pytest
from dashboard.webhook.app import app

@pytest.fixture
def client():
    with app.test_client() as client:
        yield client

def test_webhook_valid_payload(client):
    payload = {
        "event_type": "trade_update",
        "payload": {"symbol": "AAPL", "price": 150}
    }
    response = client.post('/webhook', json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'success'

def test_webhook_empty_payload(client):
    response = client.post('/webhook', data='{}', content_type='application/json')
    assert response.status_code == 400

def test_webhook_invalid_structure(client):
    payload = {"invalid": "data"}
    response = client.post('/webhook', json=payload)
    assert response.status_code == 400
