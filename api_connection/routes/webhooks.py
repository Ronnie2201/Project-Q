"""
Webhook routes for receiving external notifications
"""
import hashlib
import hmac
import json
from typing import Dict, Any, Optional
from fastapi import APIRouter, Request, HTTPException, BackgroundTasks, Header
from pydantic import BaseModel, Field
from datetime import datetime

from config import settings
from event_publisher import EventPublisher
import structlog

logger = structlog.get_logger(__name__)
router = APIRouter()

class WebhookPayload(BaseModel):
    """Base webhook payload model"""
    event: str = Field(..., description="Event type")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    data: Dict[str, Any] = Field(default_factory=dict)

class TradingWebhookPayload(WebhookPayload):
    """Trading-specific webhook payload"""
    symbol: Optional[str] = None
    order_id: Optional[str] = None
    trade_id: Optional[str] = None

class AlertWebhookPayload(WebhookPayload):
    """Alert webhook payload"""
    severity: str = Field(..., description="Alert severity")
    message: str = Field(..., description="Alert message")

def verify_webhook_signature(
    payload: bytes,
    signature: str,
    secret: str
) -> bool:
    """Verify webhook signature"""
    expected_signature = hmac.new(
        secret.encode('utf-8'),
        payload,
        hashlib.sha256
    ).hexdigest()
    
    return hmac.compare_digest(expected_signature, signature)

@router.post("/webhooks/trading")
async def receive_trading_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    payload: TradingWebhookPayload,
    x_signature: Optional[str] = Header(None, alias="X-Signature")
):
    """Receive trading webhooks"""
    try:
        # Verify signature if secret is configured
        if settings.webhook_secret and x_signature:
            body = await request.body()
            if not verify_webhook_signature(body, x_signature, settings.webhook_secret):
                raise HTTPException(status_code=401, detail="Invalid signature")
        
        logger.info("Received trading webhook", 
                   event=payload.event,
                   order_id=payload.order_id,
                   symbol=payload.symbol)
        
        # Get event publisher
        event_publisher = request.app.state.event_publisher
        
        # Process based on event type
        if payload.event == "order_filled":
            if event_publisher and payload.order_id:
                background_tasks.add_task(
                    event_publisher.publish_order_event,
                    order_id=payload.order_id,
                    event_type="ORDER_FILLED",
                    data=payload.data
                )
        
        elif payload.event == "order_canceled":
            if event_publisher and payload.order_id:
                background_tasks.add_task(
                    event_publisher.publish_order_event,
                    order_id=payload.order_id,
                    event_type="ORDER_CANCELED",
                    data=payload.data
                )
        
        elif payload.event == "trade_executed":
            if event_publisher and payload.symbol:
                background_tasks.add_task(
                    event_publisher.publish_market_event,
                    symbol=payload.symbol,
                    event_type="TRADE_EXECUTED",
                    data=payload.data
                )
        
        return {"status": "webhook_received", "event": payload.event}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to process trading webhook", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to process webhook")

@router.post("/webhooks/alerts")
async def receive_alert_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    payload: AlertWebhookPayload,
    x_signature: Optional[str] = Header(None, alias="X-Signature")
):
    """Receive alert webhooks (e.g., from monitoring systems)"""
    try:
        # Verify signature
        if settings.webhook_secret and x_signature:
            body = await request.body()
            if not verify_webhook_signature(body, x_signature, settings.webhook_secret):
                raise HTTPException(status_code=401, detail="Invalid signature")
        
        logger.warning("Received alert webhook", 
                      event=payload.event,
                      severity=payload.severity,
                      message=payload.message)
        
        # Get event publisher
        event_publisher = request.app.state.event_publisher
        
        # Publish system alert
        if event_publisher:
            background_tasks.add_task(
                event_publisher.publish_system_event,
                event_type="ALERT_RECEIVED",
                data={
                    "severity": payload.severity,
                    "message": payload.message,
                    "source": "webhook",
                    **payload.data
                }
            )
        
        # In production, you might:
        # 1. Store alert in database
        # 2. Send notifications
        # 3. Trigger automated responses
        
        return {"status": "alert_received", "severity": payload.severity}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to process alert webhook", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to process alert")

@router.post("/webhooks/custom/{webhook_id}")
async def receive_custom_webhook(
    request: Request,
    webhook_id: str,
    background_tasks: BackgroundTasks,
    x_signature: Optional[str] = Header(None, alias="X-Signature")
):
    """Receive custom webhooks with dynamic routing"""
    try:
        # Get raw body
        body = await request.body()
        payload = json.loads(body) if body else {}
        
        # Verify signature if provided
        if settings.webhook_secret and x_signature:
            if not verify_webhook_signature(body, x_signature, settings.webhook_secret):
                raise HTTPException(status_code=401, detail="Invalid signature")
        
        logger.info("Received custom webhook", 
                   webhook_id=webhook_id,
                   payload_keys=list(payload.keys()))
        
        # Get event publisher
        event_publisher = request.app.state.event_publisher
        
        # Publish custom webhook event
        if event_publisher:
            background_tasks.add_task(
                event_publisher.publish_to_redis,
                channel=f"webhooks:custom:{webhook_id}",
                event={
                    "webhook_id": webhook_id,
                    "payload": payload,
                    "received_at": datetime.utcnow().isoformat()
                }
            )
        
        return {"status": "custom_webhook_received", "webhook_id": webhook_id}
        
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to process custom webhook", 
                    webhook_id=webhook_id, 
                    error=str(e))
        raise HTTPException(status_code=500, detail="Failed to process custom webhook")

@router.get("/webhooks/test")
async def test_webhook_endpoint():
    """Test endpoint to verify webhook configuration"""
    return {
        "status": "webhook_endpoint_active",
        "timestamp": datetime.utcnow().isoformat(),
        "config": {
            "signature_required": bool(settings.webhook_secret),
            "timeout_seconds": settings.webhook_timeout
        }
    }
