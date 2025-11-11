import asyncio
import time
from fastapi import FastAPI
from src.app.app_factory import create_app
from src.config.loader import load_env, load_yaml, merge_configs
from pathlib import Path
import os
from src.data.ingest.real_time_feed import FeedManager
from src.scheduler import start_scheduler
from src.utils.logging_config import get_logger
from typing import Optional

logger = get_logger("main")

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_config() -> dict:
    env_path = os.getenv("ENV_PATH", str(BASE_DIR / "env.example"))
    defaults_path = os.getenv("DEFAULTS_YAML", str(BASE_DIR / "src/config/defaults.yaml"))
    env = load_env(env_path)
    defaults = load_yaml(defaults_path)
    cfg = merge_configs(defaults, env)
    return cfg


_config = _load_config()
app: FastAPI = create_app(_config)

# Attach objects to app.state for shared access
app.state.config = _config
app.state.start_time = time.time()

# Initialize simple in-memory feed manager and scheduler
feed_manager = FeedManager(config=_config)
app.state.feed_manager = feed_manager

# Background tasks starter
@app.on_event("startup")
async def startup_event():
    logger.info("Starting up application")
    # start feed manager
    loop = asyncio.get_event_loop()
    loop.create_task(feed_manager.start())
    # start scheduler
    start_scheduler(app.state.config, loop)
    logger.info("Background tasks scheduled")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down application")
    await feed_manager.stop()

@app.get("/api/health", response_model=dict)
async def health(uptime: Optional[bool] = True):
    now = time.time()
    uptime_sec = now - app.state.start_time
    return {
        "status": "ok",
        "uptime": round(uptime_sec, 2),
        "version": app.state.config.get("logging", {}).get("version", os.getenv("APP_VERSION", "0.0.0")),
    }
