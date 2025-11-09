import pytest
from core_trading_engine.strategy import TradingStrategy

def test_generate_signal_buy():
    strategy = TradingStrategy()
    market_data = {'price': 100}
    prediction = 0.1  # positive prediction
    signal = strategy.generate_signal(market_data, prediction)
    assert signal == 'buy'

def test_generate_signal_sell():
    strategy = TradingStrategy()
    strategy.position = 1  # currently long
    market_data = {'price': 100}
    prediction = -0.1  # negative prediction
    signal = strategy.generate_signal(market_data, prediction)
    assert signal == 'sell'

def test_generate_signal_hold():
    strategy = TradingStrategy()
    strategy.position = 1
    market_data = {'price': 100}
    prediction = 0.01
    signal = strategy.generate_signal(market_data, prediction)
    assert signal is None
