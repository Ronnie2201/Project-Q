
from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
import redis
import asyncio
from datetime import datetime
from typing import Dict, Any, List
import psutil
import os

from config import settings
from models import get_db_session

health_router = APIRouter()

class HealthCheck:
    """Health check service"""
    
    def __init__(self):
        self.checks = {
            "database": self.check_database,
            "redis": self.check_redis,
            "disk": self.check_disk,
            "memory": self.check_memory,
            "cpu": self.check_cpu,
            "ml_models": self.check_ml_models,
        }
    
    async def check_database(self) -> Dict[str, Any]:
        """Check database connection"""
        try:
            async with get_db_session() as session:
                result = await session.execute(text("SELECT 1"))
                result.scalar()
            return {"status": "healthy", "message": "Database connection OK"}
        except Exception as e:
            return {"status": "unhealthy", "message": f"Database error: {str(e)}"}
    
    async def check_redis(self) -> Dict[str, Any]:
        """Check Redis connection"""
        try:
            redis_client = redis.from_url(str(settings.REDIS_URL))
            redis_client.ping()
            return {"status": "healthy", "message": "Redis connection OK"}
        except Exception as e:
            return {"status": "unhealthy", "message": f"Redis error: {str(e)}"}
    
    async def check_disk(self) -> Dict[str, Any]:
        """Check disk space"""
        try:
            disk_usage = psutil.disk_usage('/')
            return {
                "status": "healthy",
                "message": "Disk OK",
                "total_gb": round(disk_usage.total / (1024**3), 2),
                "used_gb": round(disk_usage.used / (1024**3), 2),
                "free_gb": round(disk_usage.free / (1024**3), 2),
                "percent_used": disk_usage.percent,
            }
        except Exception as e:
            return {"status": "unhealthy", "message": f"Disk error: {str(e)}"}
    
    async def check_memory(self) -> Dict[str, Any]:
        """Check memory usage"""
        try:
            memory = psutil.virtual_memory()
            return {
                "status": "healthy",
                "message": "Memory OK",
                "total_gb": round(memory.total / (1024**3), 2),
                "available_gb": round(memory.available / (1024**3), 2),
                "percent_used": memory.percent,
            }
        except Exception as e:
            return {"status": "unhealthy", "message": f"Memory error: {str(e)}"}
    
    async def check_cpu(self) -> Dict[str, Any]:
        """Check CPU usage"""
        try:
            cpu_percent = psutil.cpu_percent(interval=1)
            return {
                "status": "healthy" if cpu_percent < 80 else "warning",
                "message": "CPU OK" if cpu_percent < 80 else "High CPU usage",
                "percent_used": cpu_percent,
                "cores": psutil.cpu_count(),
            }
        except Exception as e:
            return {"status": "unhealthy", "message": f"CPU error: {str(e)}"}
    
    async def check_ml_models(self) -> Dict[str, Any]:
        """Check ML models"""
        try:
            # This would check if models are loaded and ready
            # For now, just check if models directory exists
            models_dir = settings.ML_MODELS_DIR
            if os.path.exists(models_dir):
                models = [f for f in os.listdir(models_dir) if f.endswith(('.pkl', '.h5', '.pt'))]
                return {
                    "status": "healthy",
                    "message": f"Found {len(models)} ML models",
                    "models_count": len(models),
                }
            else:
                return {
                    "status": "warning",
                    "message": "Models directory not found",
                }
        except Exception as e:
            return {"status": "unhealthy", "message": f"ML models error: {str(e)}"}
    
    async def check_all(self) -> Dict[str, Any]:
        """Run all health checks"""
        results = {}
        overall_status = "healthy"
        
        for check_name, check_func in self.checks.items():
            try:
                result = await check_func()
                results[check_name] = result
                
                if result["status"] != "healthy":
                    overall_status = result["status"]
            except Exception as e:
                results[check_name] = {
                    "status": "unhealthy",
                    "message": f"Check failed: {str(e)}"
                }
                overall_status = "unhealthy"
        
        return {
            "status": overall_status,
            "timestamp": datetime.utcnow().isoformat(),
            "checks": results,
            "app": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "environment": settings.ENVIRONMENT,
        }

@health_router.get("/")
async def health_check():
    """Health check endpoint"""
    health = HealthCheck()
    return await health.check_all()

@health_router.get("/database")
async def database_health():
    """Database health check"""
    health = HealthCheck()
    return await health.check_database()

@health_router.get("/redis")
async def redis_health():
    """Redis health check"""
    health = HealthCheck()
    return await health.check_redis()

@health_router.get("/system")
async def system_health():
    """System health check"""
    health = HealthCheck()
    return {
        "disk": await health.check_disk(),
        "memory": await health.check_memory(),
        "cpu": await health.check_cpu(),
    }

@health_router.get("/detailed")
async def detailed_health():
    """Detailed health check with all components"""
    health = HealthCheck()
    return await health.check_all()
