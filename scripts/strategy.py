import logging
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("strategy")

class TradingStrategy:
    def __init__(self):
        self.position = 0  # Current position: positive for long, negative for short

    def generate_signal(self, market_data: Dict[str, float], prediction: Optional[float]) -> Optional[str]:
        """
        Generate trade signal based on market data and model prediction.

        Args:
            market_data: dict with keys 'price', 'volume', etc.
            prediction: model prediction value (e.g., expected price movement)

        Returns:
            'buy', 'sell', or None for hold/no action
        """
        try:
            price = market_data.get('price')
            if price is None or prediction is None:
                logger.warning("Insufficient data for strategy decision")
                return None

            # Simple threshold-based strategy example
            if prediction > 0.05 and self.position <= 0:
                logger.info(f"Signal generated: BUY at price {price}")
                self.position = 1
                return 'buy'
            elif prediction < -0.05 and self.position >= 0:
                logger.info(f"Signal generated: SELL at price {price}")
                self.position = -1
                return 'sell'
            else:
                logger.debug("No trade signal generated")
                return None
        except Exception as e:
            logger.error(f"Error in generate_signal: {e}")
            return None

if __name__ == "__main__":
    # Example usage
    strategy = TradingStrategy()
    sample_market_data = {'price': 100.0, 'volume': 1500}
    sample_prediction = 0.1  # e.g. expected price increase of 10%
    signal = strategy.generate_signal(sample_market_data, sample_prediction)
    print(f"Trading signal: {signal}")
