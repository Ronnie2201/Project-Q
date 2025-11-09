import pytest
import os
import tempfile
import shutil

@pytest.fixture(scope="session")
def temp_model_dir():
    import joblib
    import sklearn.ensemble
    import numpy as np

    temp_dir = tempfile.mkdtemp()
    model = sklearn.ensemble.RandomForestClassifier()
    X = np.array([[0, 0], [1, 1]])
    y = np.array([0, 1])
    model.fit(X, y)
    model_path = os.path.join(temp_dir, "model_1.pkl")
    joblib.dump(model, model_path)
    yield temp_dir
    shutil.rmtree(temp_dir)

@pytest.fixture
def sample_features():
    return [0.5, 1.2, 3.4, 2.1]
