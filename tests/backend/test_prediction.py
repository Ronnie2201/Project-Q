import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.models.model_registry import ModelRegistry

client = TestClient(app)

@pytest.fixture(autouse=True)
def load_model_fixture(tmp_path):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np
    import pandas as pd

    X = pd.DataFrame(np.random.rand(100, 4), columns=["feature1", "feature2", "feature3", "feature4"])
    y = np.random.choice(["buy", "sell", "hold"], size=100)
    model = RandomForestClassifier(n_estimators=10)
    model.fit(X, y)
    model_path = tmp_path / "model.pkl"
    joblib.dump(model, model_path)
    ModelRegistry().load_model(str(model_path))
    yield

def test_predict_valid():
    payload = {"features": {"feature1": 0.5, "feature2": 0.3, "feature3": 0.2, "feature4": 0.1}}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "confidence" in data

def test_predict_empty_features():
    payload = {"features": {}}
    response = client.post("/predict", json=payload)
    assert response.status_code == 400

def test_predict_no_features():
    response = client.post("/predict", json={})
    assert response.status_code == 422  # validation error
