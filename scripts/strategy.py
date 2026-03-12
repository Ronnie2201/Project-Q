import logging
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("strategy")

class TradingStrategy:
    def __init__(self):
        self.position = None  # None, 'long', 'short'

    def generate_signal(self, prediction: Dict[str, float], market_data: Dict[str, float]) -> Optional[str]:
        if not prediction or 'prediction' not in prediction:
            logger.error("Invalid prediction input")
            return None
        signal = None
        pred = prediction['prediction'].lower()
        confidence = prediction.get('confidence', 0)
        price = market_data.get('price', None)
        if price is None:
            logger.error("Market data missing price information")
            return None

        if pred == "buy" and confidence > 0.8:
            if self.position != 'long':
                signal = "enter_long"
        elif pred == "sell" and confidence > 0.8:
            if self.position != 'short':
                signal = "enter_short"
        else:
            if self.position is not None:
                signal = "exit_position"

        if signal:
            logger.info(f"Generated signal: {signal} based on prediction {pred} with confidence {confidence}")
        else:
            logger.info("No trading signal generated")

        return signal

    def update_position(self, signal: Optional[str]):
        if signal == "enter_long":
            self.position = 'long'
        elif signal == "enter_short":
            self.position = 'short'
        elif signal == "exit_position":
            self.position = None
        logger.info(f"Updated position to {self.position}")

def main():
    strategy = TradingStrategy()
    # Example inputs
    prediction = {"prediction": "buy", "confidence": 0.85}
    market_data = {"price": 100.5}

    signal = strategy.generate_signal(prediction, market_data)
    if signal:
        strategy.update_position(signal)

if __name__ == "__main__":
    main()
