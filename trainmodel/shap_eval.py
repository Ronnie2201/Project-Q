import shap
import matplotlib.pyplot as plt
import streamlit as st

def explain_model(model, X):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values

def plot_summary(shap_values, X, st_app):
    st_app.subheader("SHAP Summary Plot")
    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    st_app.pyplot(plt.gcf())
    plt.clf()

def plot_dependence(shap_values, X, st_app):
    st_app.subheader("SHAP Dependence Plot")
    feature_to_plot = X.columns[0] if len(X.columns) > 0 else None
    if feature_to_plot:
        plt.figure()
        shap.dependence_plot(feature_to_plot, shap_values, X, show=False)
        st_app.pyplot(plt.gcf())
        plt.clf()
    else:
        st_app.write("No features available for dependence plot.")
