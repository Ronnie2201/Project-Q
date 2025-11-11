from typing import Dict, Any, List
from src.utils.logging_config import get_logger

logger = get_logger("alpha_xai")


def explain_prediction(model_uri: str, features: Dict[str, Any]) -> Dict[str, Any]:
    # Dummy SHAP-like output
    feature_importances = {k: round(abs(hash(str(k)) % 100) / 100.0, 3) for k in (features or {}).keys()}
    shap_values = [{k: v * 0.01 if isinstance(v, (int, float)) else 0.0 for k, v in (features or {}).items()}]
    return {"shap_values": shap_values, "feature_importances": feature_importances, "local_explanation": "dummy explanation"}
