import uuid
from typing import Dict, Any, Tuple, List
from src.utils.logging_config import get_logger
from src.execution.adapter.simulated_broker import SimulatedBrokerAdapter
from src.utils.schemas import OrderRequest

logger = get_logger("execution_router")

# in-memory orders store
_ORDERS: Dict[str, Dict[str, Any]] = {}
_adapter = SimulatedBrokerAdapter()


def sanitize_and_submit(order: Dict[str, Any]) -> Tuple[str, float]:
    # Validate
    req = OrderRequest(**order)
    if req.size <= 0:
        raise ValueError("Size must be positive")
    order_id = str(uuid.uuid4())
    _ORDERS[order_id] = {"status": "pending", "order": req.dict(), "fills": []}
    # Risk check - in real system call risk manager
    # select adapter
    # For simulation: submit and return estimated slippage
    broker_resp = _adapter.submit_order(order_id, req.dict())
    _ORDERS[order_id]["status"] = broker_resp.get("status", "routed")
    _ORDERS[order_id]["broker_exec"] = broker_resp
    estimated_slippage = broker_resp.get("estimated_slippage", 0.0)
    return order_id, estimated_slippage


def get_order_status(order_id: str) -> Dict[str, Any]:
    return _ORDERS.get(order_id)


def list_algos() -> List[Dict[str, Any]]:
    return [{"name": "TWAP", "params": {"duration_seconds": 60, "slices": 6}}, {"name": "VWAP", "params": {}}]
