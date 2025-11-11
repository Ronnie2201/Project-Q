import random
from datetime import datetime
from src.utils.logging_config import get_logger

logger = get_logger("sim_broker")


class SimulatedBrokerAdapter:
    def __init__(self, config=None):
        self.config = config or {"slippage_pct": 0.001, "latency_ms": 50}
        self._orders = {}

    def submit_order(self, client_order_id: str, order: dict) -> dict:
        # simulate immediate fill with slippage
        price = order.get("price") or 100.0
        slippage = price * self.config["slippage_pct"] * (random.random() - 0.5)
        fill_price = price + slippage
        fill = {
            "broker_order_id": f"BRK-{client_order_id}",
            "status": "filled",
            "filled_size": order["size"],
            "avg_fill_price": round(fill_price, 4),
            "fee": round(abs(fill_price) * 0.0001 * order["size"], 6),
            "filled_at": datetime.utcnow().isoformat(),
            "estimated_slippage": round(slippage, 6),
        }
        self._orders[client_order_id] = fill
        logger.info("Simulated fill %s", fill)
        return fill

    def cancel_order(self, broker_order_id: str):
        # no-op
        return {"status": "cancelled"}

    def get_order_status(self, broker_order_id: str):
        return self._orders.get(broker_order_id)
