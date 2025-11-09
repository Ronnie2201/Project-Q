import pytest
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from trainmodel import shap_eval

@pytest.fixture
def trained_model_and_data():
    df = pd.DataFrame({
        "feature1": [1, 2, 3, 4, 5],
        "feature2": [5, 4, 3, 2, 1],
        "target": [0, 1, 0, 1, 0]
    })
    X = df[["feature1", "feature2"]]
    y = df["target"]
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    return model, X

def test_explain_model(trained_model_and_data):
    model, X = trained_model_and_data
    explainer, shap_values = shap_eval.explain_model(model, X)
    assert explainer is not None
    assert shap_values is not None

def test_plot_summary_and_dependence(trained_model_and_data):
    model, X = trained_model_and_data
    explainer, shap_values = shap_eval.explain_model(model, X)
    import streamlit as st
    # Using st.empty() for testing purposes
    st_app = st.empty()
    shap_eval.plot_summary(shap_values, X, st_app)
    shap_eval.plot_dependence(shap_values, X, st_app)
