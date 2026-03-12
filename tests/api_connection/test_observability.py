from fastapi.testclient import TestClient
from api_connection.main import app

client = TestClient(app)

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_traces_endpoint():
    response = client.get("/traces")
    assert response.status_code == 200
    assert "traces" in response.json()
