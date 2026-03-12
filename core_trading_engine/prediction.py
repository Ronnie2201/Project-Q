import os
import requests
import logging
from typing import Optional, Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("core_trading_engine.prediction")

class BackendPredictorClient:
    def __init__(self, host: str = "localhost", port: int = 8001):
        self.url = f"http://{host}:{port}/predict"

    def predict(self, features: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            response = requests.post(self.url, json={"features": features}, timeout=5)
            response.raise_for_status()
            prediction = response.json()
            logger.info(f"Received prediction: {prediction}")
            return prediction
        except requests.RequestException as e:
            logger.error(f"Backend prediction request failed: {e}")
            return None

def main():
    predictor = BackendPredictorClient()
    example_features = {"feature1": 0.5, "feature2": 1.2}
    prediction = predictor.predict(example_features)
    print(prediction)

if __name__ == "__main__":
    main()
