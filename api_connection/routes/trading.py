"""
Trading routes for order management and market data
"""
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Request, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field, validator
from datetime import datetime
import hashlib
import hmac
import time

from config import settings
from event_publisher import EventPublisher
import structlog

logger = structlog.get_logger(__name__)
router = APIRouter()

# Pydantic Models
class OrderRequest(BaseModel):
    """Request model for creating an order"""
    symbol: str = Field(..., description="Trading pair symbol (e.g., BTCUSDT)")
    side: str = Field(..., description="Order side: BUY or SELL")
    order_type: str = Field("LIMIT", description="Order type: LIMIT, MARKET, STOP_LOSS, etc.")
    quantity: float = Field(..., description="Order quantity")
    price: Optional[float] = Field(None, description="Order price (required for LIMIT orders)")
    stop_price: Optional[float] = Field(None, description="Stop price for STOP orders")
    time_in_force: str = Field("GTC", description="Time in force: GTC, IOC, FOK")
    
    @validator('side')
    def validate_side(cls, v):
        if v.upper() not in ['BUY', 'SELL']:
            raise ValueError('Side must be BUY or SELL')
        return v.upper()
    
    @validator('order_type')
    def validate_order_type(cls, v):
        valid_types = ['LIMIT', 'MARKET', 'STOP_LOSS', 'STOP_LOSS_LIMIT', 
                      'TAKE_PROFIT', 'TAKE_PROFIT_LIMIT']
        if v.upper() not in valid_types:
            raise ValueError(f'Order type must be one of {valid_types}')
        return v.upper()
    
    @validator('time_in_force')
    def validate_time_in_force(cls, v):
        valid_tif = ['GTC', 'IOC', 'FOK']
        if v.upper() not in valid_tif:
            raise ValueError(f'Time in force must be one of {valid_tif}')
        return v.upper()

class OrderResponse(BaseModel):
    """Response model for order operations"""
    order_id: str
    symbol: str
    side: str
    order_type: str
    quantity: float
    price: Optional[float]
    status: str
    created_at: datetime
    updated_at: Optional[datetime]
    fills: Optional[List[Dict[str, Any]]] = []

class CancelOrderRequest(BaseModel):
    """Request model for canceling an order"""
    symbol: str
    order_id: Optional[str] = None
    orig_client_order_id: Optional[str] = None

class MarketDataRequest(BaseModel):
    """Request model for market data"""
    symbol: str
    interval: Optional[str] = "1m"
    limit: Optional[int] = 100

# Trading Service (simplified - in production, this would connect to actual exchange)
class TradingService:
    """Service for trading operations"""
    
    def __init__(self):
        self.api_key = settings.trading_api_key
        self.api_secret = settings.trading_api_secret
        self.base_url = settings.trading_api_base_url
    
    def _generate_signature(self, params: Dict[str, Any]) -> str:
        """Generate HMAC SHA256 signature"""
        query_string = '&'.join([f"{k}={v}" for k, v in sorted(params.items())])
        return hmac.new(
            self.api_secret.encode('utf-8'),
            query_string.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
    
    async def create_order(self, order: OrderRequest) -> Dict[str, Any]:
        """Create a new order"""
        # This is a simplified example
        # In production, you would make actual API calls to the exchange
        
        order_id = f"ORDER_{int(time.time() * 1000)}"
        
        return {
            "order_id": order_id,
            "symbol": order.symbol,
            "side": order.side,
            "order_type": order.order_type,
            "quantity": order.quantity,
            "price": order.price,
            "status": "NEW",
            "created_at": datetime.utcnow()
        }
    
    async def cancel_order(self, request: CancelOrderRequest) -> Dict[str, Any]:
        """Cancel an existing order"""
        return {
            "order_id": request.order_id or request.orig_client_order_id,
            "symbol": request.symbol,
            "status": "CANCELED",
            "canceled_at": datetime.utcnow()
        }
    
    async def get_order(self, symbol: str, order_id: str) -> Dict[str, Any]:
        """Get order details"""
        return {
            "order_id": order_id,
            "symbol": symbol,
            "status": "FILLED",  # Example status
            "fills": [
                {
                    "price": 50000.0,
                    "quantity": 0.1,
                    "commission": 0.001,
                    "commission_asset": "BNB"
                }
            ]
        }
    
    async def get_klines(self, symbol: str, interval: str, limit: int) -> List[List[Any]]:
        """Get candlestick data"""
        # Simplified example - in production, fetch from exchange
        return [
            [int(time.time() * 1000), "50000.0", "51000.0", "49000.0", "50500.0", "100.5"]
            for _ in range(limit)
        ]

# Dependency
async def get_trading_service():
    """Get trading service instance"""
    return TradingService()

@router.post("/orders", response_model=OrderResponse)
async def create_order(
    request: Request,
    order: OrderRequest,
    background_tasks: BackgroundTasks,
    trading_service: TradingService = Depends(get_trading_service)
):
    """Create a new trading order"""
    try:
        # Validate trading service is configured
        if not trading_service.api_key or not trading_service.api_secret:
            raise HTTPException(
                status_code=503,
                detail="Trading service not configured"
            )
        
        logger.info("Creating order", 
                   symbol=order.symbol,
                   side=order.side,
                   order_type=order.order_type)
        
        # Create order
        order_result = await trading_service.create_order(order)
        
        # Publish order event
        event_publisher = request.app.state.event_publisher
        if event_publisher:
            background_tasks.add_task(
                event_publisher.publish_order_event,
                order_id=order_result["order_id"],
                event_type="ORDER_CREATED",
                data=order_result
            )
        
        return OrderResponse(**order_result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to create order", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to create order")

@router.delete("/orders")
async def cancel_order(
    request: Request,
    cancel_request: CancelOrderRequest,
    background_tasks: BackgroundTasks,
    trading_service: TradingService = Depends(get_trading_service)
):
    """Cancel an existing order"""
    try:
        logger.info("Canceling order", 
                   symbol=cancel_request.symbol,
                   order_id=cancel_request.order_id)
        
        # Cancel order
        result = await trading_service.cancel_order(cancel_request)
        
        # Publish cancellation event
        event_publisher = request.app.state.event_publisher
        if event_publisher:
            background_tasks.add_task(
                event_publisher.publish_order_event,
                order_id=result["order_id"],
                event_type="ORDER_CANCELED",
                data=result
            )
        
        return result
        
    except Exception as e:
        logger.error("Failed to cancel order", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to cancel order")

@router.get("/orders/{symbol}/{order_id}", response_model=OrderResponse)
async def get_order(
    symbol: str,
    order_id: str,
    trading_service: TradingService = Depends(get_trading_service)
):
    """Get order details"""
    try:
        order = await trading_service.get_order(symbol, order_id)
        return OrderResponse(**order)
    except Exception as e:
        logger.error("Failed to get order", 
                    symbol=symbol, 
                    order_id=order_id, 
                    error=str(e))
        raise HTTPException(status_code=500, detail="Failed to get order")

@router.get("/orders")
async def get_open_orders(
    symbol: Optional[str] = None,
    trading_service: TradingService = Depends(get_trading_service)
):
    """Get open orders"""
    try:
        # Simplified - in production, fetch from exchange
        return {"orders": [], "count": 0, "symbol": symbol}
    except Exception as e:
        logger.error("Failed to get open orders", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to get open orders")

@router.get("/market/klines")
async def get_klines(
    symbol: str,
    interval: str = "1m",
    limit: int = 100,
    trading_service: TradingService = Depends(get_trading_service)
):
    """Get market klines (candlestick data)"""
    try:
        klines = await trading_service.get_klines(symbol, interval, limit)
        return {
            "symbol": symbol,
            "interval": interval,
            "klines": klines,
            "count": len(klines)
        }
    except Exception as e:
        logger.error("Failed to get klines", 
                    symbol=symbol, 
                    interval=interval, 
                    error=str(e))
        raise HTTPException(status_code=500, detail="Failed to get market data")

@router.get("/market/ticker")
async def get_ticker(symbol: str):
    """Get ticker price for a symbol"""
    try:
        # Simplified example
        return {
            "symbol": symbol,
            "price": 50000.0,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.error("Failed to get ticker", symbol=symbol, error=str(e))
        raise HTTPException(status_code=500, detail="Failed to get ticker")

@router.get("/account/balance")
async def get_account_balance():
    """Get account balance"""
    try:
        # Simplified - in production, fetch from exchange
        return {
            "balances": [
                {"asset": "BTC", "free": 1.5, "locked": 0.5},
                {"asset": "USDT", "free": 50000, "locked": 10000}
            ],
            "total_value_usdt": 125000.0
        }
    except Exception as e:
        logger.error("Failed to get account balance", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to get account balance")
