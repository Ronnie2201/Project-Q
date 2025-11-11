from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from src.data.normalize.schema import TickModel
from src.utils.schemas import Signal

class BaseStrategy(ABC):
    @abstractmethod
    def on_start(self, params: Dict[str, Any]):
        raise NotImplementedError

    @abstractmethod
    def on_stop(self):
        raise NotImplementedError

    @abstractmethod
    def on_tick(self, tick: TickModel) -> Optional[Signal]:
        raise NotImplementedError
