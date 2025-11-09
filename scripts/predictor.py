import os
import sys
import json
import logging
from typing import List, Dict, Any, Optional
import joblib
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("predictor")

MODEL_REGISTRY_PATH = os.getenv('MODEL_REGISTRY_PATH', './models')

class Predictor:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or os.path.join(MODEL_REGISTRY_PATH, 'latest_model.pkl')
        self.model = self.load_model()

    def load_model(self):
        if not os.path.exists(self.model_path):
            logger.error(f"Model file not found at {self.model_path}")
            sys.exit(1)
        try:
            model = joblib.load(self.model_path)
            logger.info(f"Loaded model from {self.model_path}")
            return model
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            sys.exit(1)

    def predict(self, features: List[float]) -> Dict[str, Any]:
        try:
            features_array = np.array(features).reshape(1, -1)
            prediction = self.model.predict(features_array)
            if hasattr(self.model, "predict_proba"):
                confidence = self.model.predict_proba(features_array).max()
            else:
                confidence = None
            logger.info(f"Prediction: {prediction[0]}, Confidence: {confidence}")
            return {
                'prediction': prediction[0],
                'confidence': float(confidence) if confidence is not None else None
            }
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {'error': str(e)}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Batch or real-time prediction script")
    parser.add_argument('--input', type=str, required=True,
                        help='JSON string or path to JSON file containing features list')
    args = parser.parse_args()

    input_data = None
    try:
        if os.path.isfile(args.input):
            with open(args.input, 'r') as f:
                input_data = json.load(f)
        else:
            input_data = json.loads(args.input)
    except Exception as e:
        logger.error(f"Invalid input data: {e}")
        sys.exit(1)

    if not isinstance(input_data, list):
        logger.error("Input features should be a list of floats")
        sys.exit(1)

    predictor = Predictor()
    output = predictor.predict(input_data)
    print(json.dumps(output))
