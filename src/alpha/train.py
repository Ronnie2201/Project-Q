from typing import Dict, Any, List
from src.utils.schemas import TrainingResult
import random
from datetime import datetime
from src.utils.logging_config import get_logger

logger = get_logger("alpha_train")

# Simplified training function for demo purposes


def train_model(config_path: str, model_name: str = "demo_model") -> TrainingResult:
    # Pretend to read YAML config_path; create a model and register it
    metrics = {"auc": round(0.5 + random.random() * 0.5, 4), "precision": 0.5}
    version = int(datetime.utcnow().timestamp())
    logger.info("Trained model %s version %s metrics=%s", model_name, version, metrics)
    # store artifact to model registry
    from src.alpha import registry

    artifact_path = f"models/{model_name}/{version}"
    registry.register_model(artifact_path, model_name, {"trained_at": str(datetime.utcnow())})
    return TrainingResult(model_name=model_name, model_version=version, metrics=metrics)


# simple serving helper - load model by uri and predict by returning random values
def serve_predict(model_uri: str, features: List[Dict[str, Any]]) -> List[float]:
    preds = []
    for _ in features:
        preds.append(round(0.5 + random.random() * 0.5, 4))
    return preds
