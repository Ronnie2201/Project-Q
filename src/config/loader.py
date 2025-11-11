import os
from typing import Dict, Any
import yaml
from dotenv import dotenv_values

REQUIRED_KEYS = {"DB_URL", "BROKER_API_KEY", "MODE", "FEATURE_STORE_URL", "MODEL_REGISTRY_URL", "REDIS_URL"}


def load_env(path: str) -> Dict[str, Any]:
    """
    Load .env style file or env.example into dict.
    """
    if not os.path.exists(path):
        return {}
    data = dotenv_values(path)
    # convert to dict, drop None
    return {k: v for k, v in data.items() if v is not None}


def load_yaml(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_configs(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge env overrides (flat) into base config (nested)
    """
    cfg = dict(base) if base else {}
    # Basic mapping for known keys
    if overrides is None:
        overrides = {}
    flat = overrides
    # Map flat env vars into cfg structure as best-effort
    if "MODE" in flat:
        cfg.setdefault("mode", flat["MODE"])
    if "DB_URL" in flat:
        cfg.setdefault("db", {}).update({"url": flat["DB_URL"]})
    if "FEATURE_STORE_URL" in flat:
        cfg.setdefault("feature_store", {}).update({"url": flat["FEATURE_STORE_URL"]})
    if "MODEL_REGISTRY_URL" in flat:
        cfg.setdefault("model_registry", {}).update({"url": flat["MODEL_REGISTRY_URL"]})
    if "REDIS_URL" in flat:
        cfg.setdefault("redis", {}).update({"url": flat["REDIS_URL"]})
    # Copy remaining values
    for k, v in flat.items():
        if k not in ("MODE", "DB_URL", "FEATURE_STORE_URL", "MODEL_REGISTRY_URL", "REDIS_URL"):
            cfg.setdefault("env", {})[k] = v
    validate_cfg(cfg)
    return cfg


def validate_cfg(cfg: Dict[str, Any]) -> None:
    flat = {}
    # pull up essentials
    if isinstance(cfg.get("db"), dict):
        flat["DB_URL"] = cfg["db"].get("url")
    env = cfg.get("env", {})
    for k in ("BROKER_API_KEY", "MODE", "FEATURE_STORE_URL", "MODEL_REGISTRY_URL", "REDIS_URL"):
        if k in env:
            flat[k] = env[k]
    # fallback from top-level
    if "mode" in cfg:
        flat.setdefault("MODE", cfg["mode"])
    missing = [k for k in REQUIRED_KEYS if not flat.get(k)]
    if missing:
        raise RuntimeError(f"Missing required configuration keys: {missing}")
