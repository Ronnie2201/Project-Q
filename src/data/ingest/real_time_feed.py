import asyncio
import random
from typing import Callable, Dict, List, Any
from src.utils.logging_config import get_logger
from src.data.normalize.schema import TickModel
from datetime import datetime

logger = get_logger("feed")

class BaseConnector:
    async def connect(self):
        raise NotImplementedError

    async def subscribe(self, asset: str, callback: Callable):
        raise NotImplementedError

    async def stop(self):
        raise NotImplementedError

class SimulatedConnector(BaseConnector):
    def __init__(self, name: str = "sim"):
        self.name = name
        self._running = False
        self._tasks = []

    async def connect(self):
        self._running = True

    async def subscribe(self, asset: str, callback: Callable):
        async def _emit_loop():
            while self._running:
                tick = TickModel(
                    timestamp=datetime.utcnow(),
                    asset=asset,
                    bid=100.0 + random.random(),
                    ask=100.2 + random.random(),
                    price=100.1 + random.random(),
                    size=random.random() * 10,
                    exchange="SIMEX",
                )
                await callback(tick)
                await asyncio.sleep(1.0)

        task = asyncio.create_task(_emit_loop())
        self._tasks.append(task)

    async def stop(self):
        self._running = False
        for t in self._tasks:
            t.cancel()
        self._tasks = []


class FeedManager:
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.connectors: Dict[str, BaseConnector] = {}
        self._subscriptions: Dict[str, List[Callable]] = {}
        self._running = False

    def register_feed(self, name: str, connector: BaseConnector):
        self.connectors[name] = connector

    async def start(self):
        logger.info("FeedManager starting")
        # register simulated feed by default
        sim = SimulatedConnector()
        self.register_feed("sim", sim)
        await sim.connect()
        self._running = True
        # no auto subscriptions; consumers must subscribe

    async def stop(self):
        logger.info("FeedManager stopping")
        for c in self.connectors.values():
            try:
                await c.stop()
            except Exception:
                logger.exception("Error stopping connector")
        self._running = False

    async def subscribe(self, asset_list: List[str], callback: Callable):
        # subscribe to sim by default
        connector = self.connectors.get("sim")
        if not connector:
            raise RuntimeError("No connector registered")
        for a in asset_list:
            await connector.subscribe(a, callback)
