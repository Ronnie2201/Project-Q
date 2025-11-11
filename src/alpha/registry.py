from typing import Dict, Any, List
from src.utils.logging_config import get_logger

logger = get_logger("alpha_registry")

# Very small in-memory registry for demo purposes
_REGISTRY = {}


def register_model(artifact_path: str, model_name: str, metadata: Dict[str, Any]) -> int:
    versions = _REGISTRY.setdefault(model_name, [])
    version = int(len(versions) + 1)
    entry = {"version": version, "artifact_path": artifact_path, "metadata": metadata}
    versions.append(entry)
    logger.info("Registered model %s v%s", model_name, version)
    return version


def list_models() -> List[Dict[str, Any]]:
    out = []
    for name, versions in _REGISTRY.items():
        out.append({"name": name, "versions": versions})
    return out


def promote_model(model_name: str, version: int, stage: str):
    versions = _REGISTRY.get(model_name, [])
    for v in versions:
        if v["version"] == version:
            v["metadata"]["stage"] = stage
            logger.info("Promoted %s v%s to %s", model_name, version, stage)
            return True
    raise ValueError("Model version not found")


def get_model_uri(model_name: str, version_or_stage) -> str:
    versions = _REGISTRY.get(model_name, [])
    if isinstance(version_or_stage, int):
        for v in versions:
            if v["version"] == version_or_stage:
                return v["artifact_path"]
    else:
        # stage
        for v in versions:
            if v["metadata"].get("stage") == version_or_stage:
                return v["artifact_path"]
    raise ValueError("Model not found")
