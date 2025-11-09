import os
import logging
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, conlist
from backend.models.model_registry import ModelRegistry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("backend")

app = FastAPI(title="ML Prediction Service")

model_registry_path = os.getenv("MODEL_REGISTRY_PATH", "./models")
model_registry = ModelRegistry(model_registry_path)

class PredictionRequest(BaseModel):
    features: conlist(float, min_items=1)

class PredictionResponse(BaseModel):
    prediction: float
    confidence: Optional[float]

@app.on_event("startup")
def load_model():
    try:
        model_registry.load_latest()
        logger.info("Model loaded successfully at startup")
    except Exception as e:
        logger.error(f"Failed to load model at startup: {e}")

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if not model_registry.model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        prediction = model_registry.predict(request.features)
        return PredictionResponse(prediction=prediction['prediction'], confidence=prediction.get('confidence'))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
