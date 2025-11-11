from apscheduler.schedulers.asyncio import AsyncIOScheduler
from src.scheduler.jobs import job_daily_retrain, job_data_quality_check, job_risk_snapshot
from src.utils.logging_config import get_logger

logger = get_logger("scheduler")


def start_scheduler(config: dict, loop):
    scheduler = AsyncIOScheduler()
    scheduler.add_job(job_daily_retrain, "interval", hours=24, args=[config])
    scheduler.add_job(job_data_quality_check, "interval", minutes=60, args=[config])
    scheduler.add_job(job_risk_snapshot, "interval", minutes=5, args=[config])
    scheduler.start()
    logger.info("Scheduler started")
    return scheduler
