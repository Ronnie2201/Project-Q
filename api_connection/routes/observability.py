"""
Observability routes for monitoring and metrics
"""
from typing import Dict, Any
from fastapi import APIRouter, Request, Depends, HTTPException
from fastapi.responses import JSONResponse
import psutil
import time
from datetime import datetime

from config import settings
import structlog

logger = structlog.get_logger(__name__)
router = APIRouter()

@router.get("/metrics")
async def get_metrics():
    """Get system and application metrics"""
    try:
        # System metrics
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage('/')
        
        # Process metrics
        process = psutil.Process()
        process_memory = process.memory_info()
        
        metrics = {
            "timestamp": datetime.utcnow().isoformat(),
            "system": {
                "cpu_percent": cpu_percent,
                "memory": {
                    "total": memory.total,
                    "available": memory.available,
                    "percent": memory.percent,
                    "used": memory.used
                },
                "disk": {
                    "total": disk.total,
                    "used": disk.used,
                    "free": disk.free,
                    "percent": disk.percent
                }
            },
            "process": {
                "pid": process.pid,
                "memory_rss": process_memory.rss,
                "memory_vms": process_memory.vms,
                "cpu_percent": process.cpu_percent(),
                "num_threads": process.num_threads(),
                "create_time": datetime.fromtimestamp(process.create_time()).isoformat()
            }
        }
        
        return metrics
        
    except Exception as e:
        logger.error("Failed to collect metrics", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to collect metrics")

@router.get("/logs")
async def get_logs(
    request: Request,
    level: str = "INFO",
    limit: int = 100,
    since: str = None
):
    """Get recent logs (simplified version)"""
    # Note: In production, you'd want to integrate with a proper logging system
    # like ELK Stack, Loki, or CloudWatch
    logs = []
    
    try:
        # This is a simplified example - in production, query from your logging system
        return {
            "logs": logs,
            "count": len(logs),
            "level": level,
            "limit": limit
        }
        
    except Exception as e:
        logger.error("Failed to retrieve logs", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to retrieve logs")

@router.get("/status")
async def get_system_status():
    """Get comprehensive system status"""
    try:
        # Check various components
        status = {
            "timestamp": datetime.utcnow().isoformat(),
            "application": {
                "name": settings.app_name,
                "environment": settings.app_env,
                "debug": settings.debug,
                "status": "running"
            },
            "dependencies": {
                "redis": "healthy",  # Placeholder
                "database": "healthy" if settings.database_url else "disabled",
                "trading_api": "healthy"  # Placeholder
            },
            "resources": {
                "cpu": psutil.cpu_percent(),
                "memory": psutil.virtual_memory().percent,
                "disk": psutil.disk_usage('/').percent
            }
        }
        
        return status
        
    except Exception as e:
        logger.error("Failed to get system status", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to get system status")

@router.post("/alerts")
async def create_alert(
    request: Request,
    alert: Dict[str, Any]
):
    """Create a new alert (webhook receiver for monitoring systems)"""
    try:
        # Validate alert
        if "alert_name" not in alert or "severity" not in alert:
            raise HTTPException(status_code=400, detail="Invalid alert format")
        
        # Log the alert
        logger.warning(
            "Alert received",
            alert_name=alert.get("alert_name"),
            severity=alert.get("severity"),
            message=alert.get("message", ""),
            source=request.client.host if request.client else "unknown"
        )
        
        # In production, you might:
        # 1. Store the alert in a database
        # 2. Send notifications (email, Slack, etc.)
        # 3. Trigger automated responses
        
        return {"status": "alert_processed", "alert_id": "generated_id"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to process alert", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to process alert")

@router.get("/version")
async def get_version():
    """Get application version information"""
    return {
        "name": settings.app_name,
        "version": "1.0.0",
        "environment": settings.app_env,
        "build_date": "2024-01-01",  # This should come from build process
        "api_version": "v1"
    }
