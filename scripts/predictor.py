import os
import logging
import pickle
import json
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("predictor")

class ModelPredictor:
    def __init__(self, model_path: str):
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        logger.info(f"Loaded model from {model_path}")

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        if not features:
            raise ValueError("Features dictionary is empty")
        try:
            df = pd.DataFrame([features])
            pred_proba = self.model.predict_proba(df)[0]
            pred_label = self.model.classes_[np.argmax(pred_proba)]
            confidence = float(np.max(pred_proba))
            logger.info(f"Prediction: {pred_label}, Confidence: {confidence:.4f}")
            return {"prediction": pred_label, "confidence": confidence}
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise

def main():
    model_path = os.getenv("BACKEND_MODEL_PATH", "./models/latest_model.pkl")
    predictor = ModelPredictor(model_path)
    # Example batch prediction
    example_features = {
        "feature1": 0.5,
        "feature2": 1.2,
        "feature3": 3.4
    }
    result = predictor.predict(example_features)
    print(json.dumps(result))

if __name__ == "__main__":
    main()
