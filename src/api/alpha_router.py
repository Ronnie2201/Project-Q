from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from src.alpha import train, registry, xai

router = APIRouter()


class TrainRequest(BaseModel):
    model_name: str
    config_id: str


@router.post("/train", response_model=Dict[str, Any])
async def trigger_train(req: TrainRequest):
    job = train.train_model(req.config_id, req.model_name)
    return {"job_id": f"train_{req.model_name}_{job.model_version}", "metrics": job.metrics}


@router.get("/models", response_model=List[Dict[str, Any]])
async def list_models():
    models = registry.list_models()
    return models


class PredictRequest(BaseModel):
    model_name: str
    model_version: int
    features: List[Dict[str, Any]]


@router.post("/models/{model_name}/predict", response_model=Dict[str, Any])
async def predict(model_name: str, body: PredictRequest):
    uri = registry.get_model_uri(model_name, body.model_version)
    preds = train.serve_predict(uri, body.features)
    expl = xai.explain_prediction(uri, body.features[0] if body.features else {})
    return {"predictions": preds, "explain": expl}
