import streamlit as st
import os
import logging
from trainmodel import preprocessing, shap_eval
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trainmodel")

MODEL_SAVE_PATH = os.getenv('MODEL_REGISTRY_PATH', './models')

st.title("Project-X Training Studio")

uploaded_file = st.file_uploader("Upload CSV data for training", type=["csv"])

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.write("Data Preview:")
        st.dataframe(df.head())

        st.header("Preprocessing")
        df_clean = preprocessing.clean_data(df)
        df_features = preprocessing.feature_engineering(df_clean)
        df_scaled = preprocessing.scale_features(df_features)

        st.write("Preprocessed Data Preview:")
        st.dataframe(df_scaled.head())

        if st.button("Train Model"):
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score

            target = st.selectbox("Select target column", options=df.columns)
            X = df_scaled.drop(columns=[target])
            y = df_scaled[target]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            st.success(f"Training completed with accuracy: {acc:.4f}")

            model_version = f"model_{int(pd.Timestamp.now().timestamp())}.pkl"
            save_path = os.path.join(MODEL_SAVE_PATH, model_version)
            os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
            joblib.dump(model, save_path)
            st.info(f"Model saved as {model_version}")

            st.header("SHAP Evaluation")
            explainer, shap_values = shap_eval.explain_model(model, X_train)
            shap_eval.plot_summary(shap_values, X_train, st)
            shap_eval.plot_dependence(shap_values, X_train, st)

    except Exception as e:
        logger.error(f"Error processing uploaded data: {e}")
        st.error(f"Error: {e}")
else:
    st.info("Upload a CSV file to start training.")
