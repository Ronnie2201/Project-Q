"""
Event publishing system for trading events
"""
import asyncio
import json
import logging
from typing import Dict, Any, Optional
import aiohttp
import redis.asyncio as redis
from datetime import datetime
import structlog

from config import settings

logger = structlog.get_logger(__name__)

class EventPublisher:
    """Publish trading events to various destinations"""
    
    def __init__(self):
        self.redis_client: Optional[redis.Redis] = None
        self.session: Optional[aiohttp.ClientSession] = None
        self.connected = False
        
    async def connect(self):
        """Connect to Redis and create HTTP session"""
        try:
            # Connect to Redis
            self.redis_client = redis.from_url(
                settings.redis_url,
                max_connections=settings.redis_pool_size,
                decode_responses=True
            )
            await self.redis_client.ping()
            
            # Create HTTP session for webhooks
            self.session = aiohttp.ClientSession()
            
            self.connected = True
            logger.info("Event publisher connected successfully")
            
        except Exception as e:
            logger.error("Failed to connect event publisher", error=str(e))
            raise
    
    async def disconnect(self):
        """Cleanup connections"""
        if self.redis_client:
            await self.redis_client.close()
        
        if self.session:
            await self.session.close()
        
        self.connected = False
        logger.info("Event publisher disconnected")
    
    async def publish_to_redis(self, channel: str, event: Dict[str, Any]):
        """Publish event to Redis channel"""
        if not self.connected or not self.redis_client:
            raise RuntimeError("Event publisher not connected")
        
        try:
            event_data = {
                **event,
                "timestamp": datetime.utcnow().isoformat(),
                "source": settings.app_name
            }
            
            await self.redis_client.publish(
                channel,
                json.dumps(event_data)
            )
            
            logger.debug("Event published to Redis", channel=channel, event_type=event.get("type"))
            
        except Exception as e:
            logger.error("Failed to publish to Redis", channel=channel, error=str(e))
            raise
    
    async def send_webhook(self, url: str, payload: Dict[str, Any], 
                          headers: Optional[Dict[str, str]] = None):
        """Send event via webhook"""
        if not self.connected or not self.session:
            raise RuntimeError("Event publisher not connected")
        
        try:
            default_headers = {
                "Content-Type": "application/json",
                "User-Agent": f"{settings.app_name}/1.0.0",
            }
            
            if headers:
                default_headers.update(headers)
            
            async with self.session.post(
                url,
                json=payload,
                headers=default_headers,
                timeout=aiohttp.ClientTimeout(total=settings.webhook_timeout)
            ) as response:
                
                if response.status >= 400:
                    logger.warning("Webhook request failed", 
                                  url=url, 
                                  status=response.status)
                
                return response.status
                
        except asyncio.TimeoutError:
            logger.error("Webhook request timeout", url=url)
            raise
        except Exception as e:
            logger.error("Failed to send webhook", url=url, error=str(e))
            raise
    
    async def publish_order_event(self, order_id: str, event_type: str, 
                                 data: Dict[str, Any]):
        """Publish order-related event"""
        event = {
            "type": event_type,
            "order_id": order_id,
            "data": data
        }
        
        # Publish to Redis
        await self.publish_to_redis(f"orders:{order_id}", event)
        await self.publish_to_redis("orders:all", event)
        
        # Log the event
        logger.info("Order event published", 
                   order_id=order_id, 
                   event_type=event_type)
        
        return event
    
    async def publish_market_event(self, symbol: str, event_type: str,
                                  data: Dict[str, Any]):
        """Publish market-related event"""
        event = {
            "type": event_type,
            "symbol": symbol,
            "data": data
        }
        
        # Publish to Redis
        await self.publish_to_redis(f"market:{symbol}", event)
        await self.publish_to_redis("market:all", event)
        
        logger.debug("Market event published", 
                    symbol=symbol, 
                    event_type=event_type)
        
        return event
    
    async def publish_system_event(self, event_type: str, data: Dict[str, Any]):
        """Publish system-related event"""
        event = {
            "type": event_type,
            "data": data
        }
        
        # Publish to Redis
        await self.publish_to_redis("system:events", event)
        
        logger.info("System event published", event_type=event_type)
        
        return event
    
    async def keep_alive(self):
        """Keep connections alive"""
        while self.connected:
            try:
                if self.redis_client:
                    await self.redis_client.ping()
                
                await asyncio.sleep(60)  # Ping every minute
                
            except Exception as e:
                logger.error("Keep alive failed", error=str(e))
                self.connected = False
                break
