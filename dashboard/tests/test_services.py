"""
Tests for trading services
"""
import pytest
from unittest.mock import Mock, patch
from app.services import TradingService
from config import Config


class TestTradingService:
    
    @pytest.fixture
    def mock_config(self):
        config = Config()
        config.TRADING_MODE = 'paper'
        config.DEFAULT_EXCHANGE = 'binance'
        return config
    
    @pytest.fixture
    def trading_service(self, mock_config):
        with patch('app.services.ccxt.binance') as mock_exchange:
            service = TradingService(mock_config)
            service.exchange = mock_exchange
            return service
    
    def test_initialization(self, trading_service):
        assert trading_service.config.TRADING_MODE == 'paper'
        assert trading_service.config.DEFAULT_EXCHANGE == 'binance'
    
    def test_get_account_info(self, trading_service):
        # Mock exchange response
        trading_service.exchange.fetch_balance.return_value = {
            'total': {'USDT': 10000, 'BTC': 0.5},
            'free': {'USDT': 8000, 'BTC': 0.5},
            'used': {'USDT': 2000, 'BTC': 0}
        }
        
        account_info = trading_service.get_account_info()
        
        assert 'balance' in account_info
        assert account_info['balance'] == 10000
        assert 'available' in account_info
        assert account_info['available'] == 8000
    
    def test_place_order_market(self, trading_service):
        # Mock order placement
        trading_service.exchange.create_market_order.return_value = {
            'id': '12345',
            'symbol': 'BTC/USDT',
            'side': 'buy',
            'type': 'market',
            'amount': 0.01,
            'price': None,
            'status': 'open'
        }
        
        order = trading_service.place_order(
            symbol='BTC/USDT',
            side='buy',
            quantity=0.01,
            order_type='market'
        )
        
        assert order['id'] == '12345'
        assert order['symbol'] == 'BTC/USDT'
        assert order['side'] == 'buy'
        trading_service.exchange.create_market_order.assert_called_once()
    
    def test_cancel_order(self, trading_service):
        # Mock order cancellation
        trading_service.exchange.fetch_order.return_value = {
            'id': '12345',
            'status': 'open'
        }
        trading_service.exchange.cancel_order.return_value = True
        
        result = trading_service.cancel_order('12345')
        
        assert result is True
        trading_service.exchange.cancel_order.assert_called_once_with('12345')
