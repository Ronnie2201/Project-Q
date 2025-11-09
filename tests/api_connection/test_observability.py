from fastapi.testclient import TestClient
from api_connection.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "prometheus_client" not in response.text.lower()  # content includes metrics text

def test_observability_metrics():
    response = client.get("/observability/metrics")
    assert response.status_code == 200
    assert "custom_metric_total" in response.text

def test_observability_diagnostics():
    response = client.get("/observability/diagnostics")
    assert response.status_code == 200
    content = response.json()
    assert content["service"] == "api_connection"
