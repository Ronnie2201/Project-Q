import os
import logging
from typing import Optional, List, Dict, Any
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("core_trading_engine.prediction")

BACKEND_URL = f"http://{os.getenv('BACKEND_HOST', 'localhost')}:{os.getenv('BACKEND_PORT', '8002')}"

class PredictionClient:
    def __init__(self, backend_url: Optional[str] = None):
        self.backend_url = backend_url or BACKEND_URL

    def get_prediction(self, features: List[float]) -> Dict[str, Any]:
        payload = {"features": features}
        try:
            response = requests.post(f"{self.backend_url}/predict", json=payload, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Prediction request failed: {e}")
            return {"error": str(e)}
