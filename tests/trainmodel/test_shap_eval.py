import pytest
import pandas as pd
from trainmodel import shap_eval
from sklearn.ensemble import RandomForestClassifier
import numpy as np

@pytest.fixture
def model_and_data():
    X = pd.DataFrame(np.random.rand(20, 4), columns=["feature1", "feature2", "feature3", "feature4"])
    y = (X["feature1"] > 0.5).astype(int)
    model = RandomForestClassifier(n_estimators=10)
    model.fit(X, y)
    return model, X

def test_explain_model(model_and_data):
    model, X = model_and_data
    explainer, shap_values = shap_eval.explain_model(model, X)
    assert explainer is not None
    assert shap_values is not None

def test_plot_shap_summary_and_dependence(model_and_data):
    model, X = model_and_data
    explainer, shap_values = shap_eval.explain_model(model, X)
    shap_eval.plot_shap_summary(explainer, shap_values, X)
    shap_eval.plot_shap_dependence(explainer, shap_values, X)
