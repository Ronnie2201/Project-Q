import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.models.model_registry import ModelRegistry

client = TestClient(app)

def test_predict_success(monkeypatch, sample_features):
    class DummyModel:
        def predict(self, X):
            return [1]
        def predict_proba(self, X):
            return [[0.1, 0.9]]

    monkeypatch.setattr(ModelRegistry, "load_latest", lambda self: setattr(self, "model", DummyModel()))
    monkeypatch.setattr(ModelRegistry, "__init__", lambda self, path: None)
    monkeypatch.setattr(ModelRegistry, "model", DummyModel())

    response = client.post("/predict", json={"features": sample_features})
    assert response.status_code == 200
    json_resp = response.json()
    assert "prediction" in json_resp
    assert "confidence" in json_resp

def test_predict_no_model(monkeypatch):
    monkeypatch.setattr(ModelRegistry, "model", None)
    response = client.post("/predict", json={"features": [1.0, 2.0]})
    assert response.status_code == 503

def test_predict_invalid_input():
    response = client.post("/predict", json={"features": []})
    assert response.status_code == 422
