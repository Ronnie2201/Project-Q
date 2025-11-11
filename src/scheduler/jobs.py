from src.utils.logging_config import get_logger
from datetime import datetime

logger = get_logger("scheduler_jobs")


def job_daily_retrain(config):
    logger.info("Daily retrain job triggered at %s", datetime.utcnow().isoformat())
    # placeholder: would call alpha retrain pipelines


def job_data_quality_check(config):
    logger.info("Data quality check job triggered at %s", datetime.utcnow().isoformat())
    # placeholder


def job_risk_snapshot(config):
    logger.info("Risk snapshot job triggered at %s", datetime.utcnow().isoformat())
    # placeholder
