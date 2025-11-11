from fastapi import APIRouter, Query
from typing import List, Optional
from prometheus_client import generate_latest, CollectorRegistry, CONTENT_TYPE_LATEST

from src.monitoring.metrics import collect_metrics, get_active_alerts
from fastapi.responses import Response

router = APIRouter()


@router.get("/metrics")
async def metrics():
    # return prometheus metrics text format
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


@router.get("/alerts")
async def alerts():
    alerts = get_active_alerts()
    return {"alerts": alerts}


@router.get("/logs")
async def logs(service: Optional[str] = None, start: Optional[str] = None, end: Optional[str] = None):
    # For demo return stub logs
    return {"service": service or "all", "logs": [{"ts": "2025-01-01T00:00:00Z", "msg": "demo log"}]}
