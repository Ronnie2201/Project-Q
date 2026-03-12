"""
Health check endpoints
"""
from typing import Dict, Any
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
import redis.asyncio as redis
import aiohttp
import asyncio
from datetime import datetime

from config import settings
from event_publisher import EventPublisher

health_router = APIRouter()

async def get_redis_connection() -> redis.Redis:
    """Create Redis connection for health checks"""
    return redis.from_url(settings.redis_url, decode_responses=True)

async def check_redis() -> Dict[str, Any]:
    """Check Redis connection"""
    try:
        client = await get_redis_connection()
        pong = await client.ping()
        await client.close()
        
        return {
            "status": "healthy" if pong else "unhealthy",
            "message": "Redis is responding" if pong else "Redis not responding"
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "message": str(e)
        }

async def check_trading_api() -> Dict[str, Any]:
    """Check trading API connection"""
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Simple endpoint to check API connectivity
            url = f"{settings.trading_api_base_url}/api/v3/ping"
            async with session.get(url) as response:
                if response.status == 200:
                    return {
                        "status": "healthy",
                        "message": "Trading API is responding"
                    }
                else:
                    return {
                        "status": "unhealthy",
                        "message": f"Trading API returned {response.status}"
                    }
    except Exception as e:
        return {
            "status": "unhealthy",
            "message": str(e)
        }

async def check_database() -> Dict[str, Any]:
    """Check database connection"""
    if not settings.database_url:
        return {
            "status": "disabled",
            "message": "Database not configured"
        }
    
    try:
        # Simple database check (modify based on your database)
        # This is a placeholder - implement based on your actual database
        return {
            "status": "healthy",
            "message": "Database is responding"
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "message": str(e)
        }

@health_router.get("/")
async def health_check():
    """Basic health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": settings.app_name,
        "version": "1.0.0"
    }

@health_router.get("/detailed")
async def detailed_health_check():
    """Detailed health check with all dependencies"""
    checks = {}
    
    # Run checks in parallel
    redis_check, api_check, db_check = await asyncio.gather(
        check_redis(),
        check_trading_api(),
        check_database()
    )
    
    checks["redis"] = redis_check
    checks["trading_api"] = api_check
    checks["database"] = db_check
    
    # Determine overall status
    all_healthy = all(
        check.get("status") in ["healthy", "disabled"]
        for check in checks.values()
    )
    
    return {
        "status": "healthy" if all_healthy else "unhealthy",
        "timestamp": datetime.utcnow().isoformat(),
        "checks": checks
    }

@health_router.get("/ready")
async def readiness_probe():
    """Readiness probe for Kubernetes/Docker"""
    checks = await asyncio.gather(
        check_redis(),
        check_database()
    )
    
    ready = all(
        check.get("status") in ["healthy", "disabled"]
        for check in checks
    )
    
    if ready:
        return JSONResponse(
            content={"status": "ready"},
            status_code=200
        )
    else:
        return JSONResponse(
            content={"status": "not ready"},
            status_code=503
        )

@health_router.get("/live")
async def liveness_probe():
    """Liveness probe for Kubernetes/Docker"""
    return JSONResponse(
        content={"status": "alive"},
        status_code=200
    )

@health_router.get("/metrics")
async def metrics():
    """Return application metrics (placeholder for Prometheus)"""
    # In production, you'd use prometheus_client
    return {
        "requests_processed": 0,  # Placeholder
        "orders_created": 0,      # Placeholder
        "errors_count": 0,        # Placeholder
        "uptime": "0s"            # Placeholder
    }
