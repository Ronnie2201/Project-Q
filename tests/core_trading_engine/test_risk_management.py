import pytest
from core_trading_engine.risk_management import RiskManager

def test_position_limit():
    rm = RiskManager(max_position_size=100)
    assert rm.check_position_limits('AAPL', 50) is True
    assert rm.check_position_limits('AAPL', 150) is False

def test_drawdown_limit():
    rm = RiskManager(max_drawdown=0.1)
    assert rm.check_drawdown(0.05) is True
    assert rm.check_drawdown(0.15) is False

def test_stop_loss():
    rm = RiskManager()
    assert rm.enforce_stop_loss('AAPL', current_price=90, stop_loss_price=100) is True
    assert rm.enforce_stop_loss('AAPL', current_price=110, stop_loss_price=100) is False

def test_evaluate_risk():
    rm = RiskManager(max_position_size=100, max_drawdown=0.1)
    portfolio = {'positions': {'AAPL': 50}, 'drawdown': 0.05}
    assert rm.evaluate_risk(portfolio) is True
    portfolio = {'positions': {'AAPL': 150}, 'drawdown': 0.05}
    assert rm.evaluate_risk(portfolio) is False
    portfolio = {'positions': {'AAPL': 50}, 'drawdown': 0.15}
    assert rm.evaluate_risk(portfolio) is False
