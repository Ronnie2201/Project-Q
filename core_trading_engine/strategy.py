from scripts.strategy import TradingStrategy

def main():
    strategy = TradingStrategy()
    prediction = {"prediction": "buy", "confidence": 0.9}
    market_data = {"price": 100.0}
    signal = strategy.generate_signal(prediction, market_data)
    if signal:
        strategy.update_position(signal)
        print(f"Trading signal: {signal}")
    else:
        print("No trading signal generated")

if __name__ == "__main__":
    main()
