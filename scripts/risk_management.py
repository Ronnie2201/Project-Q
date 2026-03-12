import logging
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("risk_management")

class RiskManager:
    def __init__(self, max_exposure: float, stop_loss_pct: float):
        if max_exposure <= 0:
            raise ValueError("max_exposure must be positive")
        if not (0 < stop_loss_pct < 1):
            raise ValueError("stop_loss_pct must be between 0 and 1")
        self.max_exposure = max_exposure
        self.stop_loss_pct = stop_loss_pct

    def check_position_size(self, current_exposure: float) -> bool:
        if current_exposure > self.max_exposure:
            logger.warning(f"Exposure {current_exposure} exceeds max {self.max_exposure}")
            return False
        logger.info(f"Exposure {current_exposure} within limit {self.max_exposure}")
        return True

    def check_stop_loss(self, entry_price: float, current_price: float) -> bool:
        if current_price < entry_price * (1 - self.stop_loss_pct):
            logger.warning(f"Stop-loss triggered: Current price {current_price} below threshold")
            return True
        return False

    def enforce_limits(self, positions: Dict[str, Dict[str, float]]) -> None:
        for symbol, pos in positions.items():
            size = pos.get("size", 0)
            entry_price = pos.get("entry_price", 0)
            current_price = pos.get("current_price", 0)
            if not self.check_position_size(size):
                logger.warning(f"Position size limit exceeded for {symbol}")
            if self.check_stop_loss(entry_price, current_price):
                logger.warning(f"Stop-loss enforced for {symbol}")

def main():
    risk_manager = RiskManager(max_exposure=100000, stop_loss_pct=0.05)
    positions = {
        "AAPL": {"size": 50000, "entry_price": 150, "current_price": 140},
        "GOOG": {"size": 60000, "entry_price": 2700, "current_price": 2750},
    }
    risk_manager.enforce_limits(positions)

if __name__ == "__main__":
    main()
