from typing import Dict, Any, List
import pandas as pd
from dataclasses import dataclass
from datetime import datetime
from src.utils.logging_config import get_logger

logger = get_logger("backtester")


@dataclass
class BacktestResult:
    equity_curve: List[float]
    trades: List[Dict[str, Any]]
    metrics: Dict[str, float]


class Backtester:
    def __init__(self):
        pass

    def run(self, strategy, market_data: pd.DataFrame, start: datetime, end: datetime, resolution: str = "1m") -> BacktestResult:
        # naive backtester: step through market_data, call strategy.on_tick, collect signals, simulate fills
        equity = 100000.0
        equity_curve = []
        trades = []
        for idx, row in market_data.iterrows():
            # create lightweight tick object
            try:
                tick = type("T", (), {"timestamp": row["timestamp"], "asset": row["asset"], "price": row["close"]})
            except Exception:
                continue
            sig = strategy.on_tick(tick)
            if sig:
                # simulate immediate fill at price
                price = getattr(tick, "price", row.get("close", 0.0))
                notional = sig.size * price
                # naive PnL: assume round trip next bar movement = 0
                trades.append({"asset": sig.asset, "side": sig.side, "size": sig.size, "price": price})
            equity_curve.append(equity)
        metrics = {"sharpe": 0.0, "max_drawdown": 0.0, "win_rate": 0.0}
        return BacktestResult(equity_curve=equality := equity_curve, trades=trades, metrics=metrics)
