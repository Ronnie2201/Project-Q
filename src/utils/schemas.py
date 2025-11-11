from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class HealthResponse(BaseModel):
    status: str
    uptime: float
    version: str


class OrderSlice(BaseModel):
    slice_id: str
    size: float
    price: Optional[float] = None
    eta: Optional[datetime] = None


class OrderRequest(BaseModel):
    client_order_id: Optional[str]
    strategy_id: Optional[str]
    asset: str
    side: str  # "buy"|"sell"
    size: float
    price: Optional[float] = None
    order_type: str = "market"  # market|limit
    asset_class: str = "equity"
    meta: Optional[Dict[str, Any]] = None


class Signal(BaseModel):
    asset: str
    side: str
    size: float
    price: Optional[float]
    confidence: float
    source_model: Optional[str]
    timestamp: datetime


class Fill(BaseModel):
    fill_id: str
    execution_order_id: str
    broker_order_id: str
    fill_size: float
    fill_price: float
    fee: float
    timestamp: datetime


class Position(BaseModel):
    account_id: str
    asset: str
    size: float
    avg_price: float
    realized_pnl: float
    unrealized_pnl: float


class TrainingResult(BaseModel):
    model_name: str
    model_version: int
    metrics: Dict[str, float]
