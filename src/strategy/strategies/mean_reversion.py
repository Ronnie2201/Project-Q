from src.strategy.base import BaseStrategy
from src.utils.schemas import Signal
from src.data.normalize.schema import TickModel
from datetime import datetime
import random


class MeanReversionStrategy(BaseStrategy):
    def __init__(self, strategy_id: str, lookback: int = 20, zscore_threshold: float = 2.0, position_limit: float = 100.0):
        self.strategy_id = strategy_id
        self.lookback = lookback
        self.zscore_threshold = zscore_threshold
        self.position_limit = position_limit
        self.prices = []

    def on_start(self, params):
        self.prices = []

    def on_stop(self):
        self.prices = []

    def on_tick(self, tick: TickModel):
        price = tick.price
        self.prices.append(price)
        if len(self.prices) < self.lookback:
            return None
        window = self.prices[-self.lookback:]
        mean = sum(window) / len(window)
        std = (sum((p - mean) ** 2 for p in window) / len(window)) ** 0.5
        if std == 0:
            return None
        z = (price - mean) / std
        if abs(z) > self.zscore_threshold:
            side = "sell" if z > 0 else "buy"
            size = min(self.position_limit, max(1.0, abs(z)))
            sig = Signal(
                asset=tick.asset,
                side=side,
                size=size,
                price=None,
                confidence=min(1.0, abs(z) / 5.0),
                source_model=self.strategy_id,
                timestamp=datetime.utcnow(),
            )
            return sig
        return None
