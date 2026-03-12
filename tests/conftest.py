import pytest
import os
import tempfile

@pytest.fixture(scope="session")
def temp_model_file():
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np
    import pandas as pd

    X = pd.DataFrame(np.random.rand(100, 4), columns=["feature1", "feature2", "feature3", "feature4"])
    y = np.random.choice(["buy", "sell", "hold"], size=100)
    model = RandomForestClassifier(n_estimators=10)
    model.fit(X, y)

    tmpdir = tempfile.TemporaryDirectory()
    model_path = os.path.join(tmpdir.name, "test_model.pkl")
    joblib.dump(model, model_path)

    yield model_path

    tmpdir.cleanup()
