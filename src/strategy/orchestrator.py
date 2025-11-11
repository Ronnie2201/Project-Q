from typing import Dict, Any, Callable, List, Optional
from src.utils.logging_config import get_logger
from src.strategy.base import BaseStrategy
from datetime import datetime
from threading import Lock

logger = get_logger("orchestrator")


class StrategyOrchestrator:
    def __init__(self):
        self._strategies: Dict[str, BaseStrategy] = {}
        self._active: Dict[str, Dict[str, Any]] = {}
        self._lock = Lock()

    def register_strategy(self, strategy_id: str, strategy: BaseStrategy):
        with self._lock:
            self._strategies[strategy_id] = strategy
            logger.info("Registered strategy %s", strategy_id)

    def start(self, strategy_id: str, mode: str = "paper"):
        with self._lock:
            if strategy_id not in self._strategies:
                raise ValueError("Strategy not registered")
            inst = self._strategies[strategy_id]
            inst.on_start({"mode": mode})
            self._active[strategy_id] = {"started_at": datetime.utcnow().isoformat(), "mode": mode, "positions": {}, "metrics": {}}
            logger.info("Started strategy %s in %s mode", strategy_id, mode)

    def stop(self, strategy_id: str):
        with self._lock:
            inst = self._strategies.get(strategy_id)
            if not inst:
                return
            try:
                inst.on_stop()
            finally:
                self._active.pop(strategy_id, None)
                logger.info("Stopped strategy %s", strategy_id)

    def status(self, strategy_id: str):
        return self._active.get(strategy_id)

    def on_tick(self, tick):
        # route tick to all active strategies
        for sid, inst in self._strategies.items():
            try:
                sig = inst.on_tick(tick)
                if sig:
                    # Here we'd normally combine & submit orders
                    logger.info("Strategy %s generated signal %s", sid, sig.dict() if hasattr(sig, "dict") else str(sig))
            except Exception:
                logger.exception("Error processing tick for strategy %s", sid)
