import logging
from typing import Dict, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("risk_management")

class RiskManager:
    def __init__(self, max_position_size: float = 100000.0, max_drawdown: float = 0.1):
        """
        Initialize risk manager with limits.

        Args:
            max_position_size: Maximum allowed position size in USD
            max_drawdown: Maximum allowed drawdown percentage (e.g., 0.1 for 10%)
        """
        self.max_position_size = max_position_size
        self.max_drawdown = max_drawdown
        self.current_drawdown = 0.0
        self.positions = {}

    def update_position(self, symbol: str, position_size: float) -> None:
        self.positions[symbol] = position_size
        logger.debug(f"Updated position for {symbol}: {position_size}")

    def calculate_total_exposure(self) -> float:
        total_exposure = sum(abs(size) for size in self.positions.values())
        logger.debug(f"Total exposure: {total_exposure}")
        return total_exposure

    def check_position_limits(self, symbol: str, proposed_size: float) -> bool:
        if abs(proposed_size) > self.max_position_size:
            logger.warning(f"Position size {proposed_size} exceeds max allowed {self.max_position_size}")
            return False
        return True

    def check_drawdown(self, current_drawdown: float) -> bool:
        self.current_drawdown = current_drawdown
        if self.current_drawdown > self.max_drawdown:
            logger.warning(f"Current drawdown {self.current_drawdown} exceeds max allowed {self.max_drawdown}")
            return False
        return True

    def enforce_stop_loss(self, symbol: str, current_price: float, stop_loss_price: float) -> bool:
        if current_price <= stop_loss_price:
            logger.info(f"Stop loss triggered for {symbol} at price {current_price}")
            return True
        return False

    def evaluate_risk(self, portfolio: Dict[str, Any]) -> bool:
        """
        Evaluate portfolio risk and return False if limits exceeded.

        Args:
            portfolio: dict with keys 'positions', 'drawdown', etc.

        Returns:
            True if risk is acceptable, False if action required.
        """
        positions = portfolio.get('positions', {})
        drawdown = portfolio.get('drawdown', 0.0)

        for symbol, size in positions.items():
            if not self.check_position_limits(symbol, size):
                logger.error(f"Position limit exceeded for {symbol}")
                return False

        if not self.check_drawdown(drawdown):
            logger.error("Drawdown limit exceeded")
            return False

        logger.info("Risk check passed")
        return True

if __name__ == "__main__":
    # Example usage
    risk_manager = RiskManager()
    risk_manager.update_position('AAPL', 50000)
    risk_manager.update_position('GOOG', 60000)
    total = risk_manager.calculate_total_exposure()
    print(f"Total exposure: {total}")

    acceptable = risk_manager.evaluate_risk({
        'positions': {'AAPL': 50000, 'GOOG': 60000},
        'drawdown': 0.05
    })
    print(f"Risk acceptable: {acceptable}")
