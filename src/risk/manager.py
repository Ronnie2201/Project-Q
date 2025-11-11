from typing import Dict, Any
from src.utils.logging_config import get_logger

logger = get_logger("risk_manager")


class RiskManager:
    def __init__(self):
        # simplistic static limits
        self._limits = {
            "equity_max_notional": 1_000_000,
            "max_daily_loss_pct": 0.1,
        }
        self._overrides = {}

    def get_limits(self) -> Dict[str, Any]:
        merged = dict(self._limits)
        merged.update(self._overrides)
        return merged

    def override_limit(self, limit_id: str, new_value: float, reason: str):
        self._overrides[limit_id] = new_value
        logger.info("Limit %s overridden to %s reason=%s", limit_id, new_value, reason)

    def pre_trade_check(self, order: Dict[str, Any]) -> Dict[str, Any]:
        # very simple check: notional cap
        notional = (order.get("price") or 100.0) * order["size"]
        if notional > self._limits["equity_max_notional"]:
            return {"allow": False, "reason_code": "exceeds_notional"}
        return {"allow": True, "adjusted_size": order["size"]}

    def simulate(self, portfolio: Dict[str, float], shock_params: Dict[str, Any]):
        # dummy simulation returns stress metric
        total = sum(abs(v) for v in portfolio.values()) or 1.0
        shock = shock_params.get("shock_pct", 0.1)
        loss = total * shock
        return {"stress_loss": loss, "shock_pct": shock}
