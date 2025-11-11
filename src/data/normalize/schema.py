from pydantic import BaseModel
from datetime import datetime
from typing import Optional


class TickModel(BaseModel):
    timestamp: datetime
    asset: str
    bid: float
    ask: float
    price: float
    size: float
    exchange: Optional[str]


class OHLCVModel(BaseModel):
    timestamp: datetime
    asset: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    trades: Optional[int] = 0
