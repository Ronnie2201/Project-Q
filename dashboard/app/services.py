import ccxt
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import structlog
from .models import Order, Position, Trade, Account, MarketData, OrderSide, OrderType, OrderStatus
from config import config
import talib
from dataclasses import asdict

logger = structlog.get_logger(__name__)

class TradingService:
    """Main trading service handling all trading operations"""
    
    def __init__(self, config):
        self.config = config
        self.exchange = self._initialize_exchange()
        self.positions = {}
        self.orders = {}
        self.trades = []
        
    def _initialize_exchange(self):
        """Initialize exchange connection"""
        exchange_config = self.config.get_exchange_config()
        
        if self.config.DEFAULT_EXCHANGE == 'binance':
            exchange_class = ccxt.binance
        elif self.config.DEFAULT_EXCHANGE == 'coinbase':
            exchange_class = ccxt.coinbase
        elif self.config.DEFAULT_EXCHANGE == 'kraken':
            exchange_class = ccxt.kraken
        else:
            exchange_class = ccxt.binance
        
        exchange = exchange_class(exchange_config)
        
        if self.config.TRADING_MODE == 'paper':
            exchange.set_sandbox_mode(True)
            logger.info("Running in paper trading mode")
        
        return exchange
    
    def get_account_info(self) -> Dict[str, Any]:
        """Get account information"""
        try:
            balance = self.exchange.fetch_balance()
            
            account = Account(
                balance=float(balance['total'].get('USDT', 0)),
                available=float(balance['free'].get('USDT', 0)),
                reserved=float(balance['used'].get('USDT', 0)),
                total_pnl=self._calculate_total_pnl(),
                daily_pnl=self._calculate_daily_pnl(),
                equity=float(balance['total'].get('USDT', 0)) + self._calculate_total_pnl(),
                currencies=[
                    {'currency': k, 'total': v, 'free': balance['free'].get(k, 0)}
                    for k, v in balance['total'].items() if v > 0
                ]
            )
            
            return account.to_dict()
        except Exception as e:
            logger.error("Error fetching account info", error=str(e))
            raise
    
    def get_positions(self) -> List[Dict[str, Any]]:
        """Get current positions"""
        try:
            balance = self.exchange.fetch_balance()
            positions = []
            
            for currency, amount in balance['total'].items():
                if currency != 'USDT' and amount > 0:
                    ticker = self.exchange.fetch_ticker(f"{currency}/USDT")
                    
                    position = Position(
                        symbol=f"{currency}/USDT",
                        quantity=float(amount),
                        entry_price=self._get_average_entry_price(currency),
                        current_price=float(ticker['last']),
                        unrealized_pnl=(float(ticker['last']) - self._get_average_entry_price(currency)) * float(amount),
                        unrealized_pnl_percent=((float(ticker['last']) - self._get_average_entry_price(currency)) / 
                                               self._get_average_entry_price(currency)) * 100
                    )
                    positions.append(position.to_dict())
            
            return positions
        except Exception as e:
            logger.error("Error fetching positions", error=str(e))
            raise
    
    def get_ohlcv(self, symbol: str, timeframe: str = '1h', limit: int = 100) -> List[Dict[str, Any]]:
        """Get OHLCV data for a symbol"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            
            data = []
            for candle in ohlcv:
                market_data = MarketData(
                    symbol=symbol,
                    timestamp=datetime.fromtimestamp(candle[0] / 1000),
                    open=float(candle[1]),
                    high=float(candle[2]),
                    low=float(candle[3]),
                    close=float(candle[4]),
                    volume=float(candle[5])
                )
                data.append(market_data.to_dict())
            
            return data
        except Exception as e:
            logger.error("Error fetching OHLCV", symbol=symbol, error=str(e))
            raise
    
    def place_order(self, symbol: str, side: str, quantity: float, 
                   order_type: str = 'market', price: Optional[float] = None) -> Dict[str, Any]:
        """Place a new order"""
        try:
            # Validate risk limits
            self._validate_risk_limits(symbol, quantity, side)
            
            if order_type == 'market':
                order = self.exchange.create_market_order(
                    symbol=symbol,
                    side=side,
                    amount=quantity
                )
            elif order_type == 'limit' and price:
                order = self.exchange.create_limit_order(
                    symbol=symbol,
                    side=side,
                    amount=quantity,
                    price=price
                )
            else:
                raise ValueError(f"Unsupported order type: {order_type}")
            
            order_model = Order(
                id=order['id'],
                symbol=symbol,
                side=OrderSide(side),
                type=OrderType(order_type),
                quantity=quantity,
                price=price,
                status=OrderStatus(order['status']),
                created_at=datetime.utcnow()
            )
            
            self.orders[order['id']] = order_model
            logger.info("Order placed", order_id=order['id'], symbol=symbol, side=side)
            
            return order_model.to_dict()
        except Exception as e:
            logger.error("Error placing order", symbol=symbol, error=str(e))
            raise
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order"""
        try:
            # First try to get order from exchange
            order = self.exchange.fetch_order(order_id)
            
            if order['status'] in ['open', 'pending']:
                result = self.exchange.cancel_order(order_id)
                
                if result:
                    if order_id in self.orders:
                        self.orders[order_id].status = OrderStatus.CANCELLED
                    logger.info("Order cancelled", order_id=order_id)
                    return True
            return False
        except Exception as e:
            logger.error("Error cancelling order", order_id=order_id, error=str(e))
            raise
    
    def calculate_indicators(self, symbol: str, indicators: List[str]) -> Dict[str, Any]:
        """Calculate technical indicators"""
        try:
            # Fetch OHLCV data
            ohlcv = self.get_ohlcv(symbol, '1h', 200)
            
            if not ohlcv:
                return {}
            
            df = pd.DataFrame(ohlcv)
            result = {'symbol': symbol, 'timestamp': datetime.utcnow().isoformat()}
            
            for indicator in indicators:
                if indicator == 'RSI':
                    result['RSI'] = talib.RSI(df['close'].values, timeperiod=14)[-1]
                elif indicator == 'MACD':
                    macd, signal, hist = talib.MACD(df['close'].values)
                    result['MACD'] = macd[-1]
                    result['MACD_signal'] = signal[-1]
                    result['MACD_hist'] = hist[-1]
                elif indicator == 'BB':
                    upper, middle, lower = talib.BBANDS(df['close'].values)
                    result['BB_upper'] = upper[-1]
                    result['BB_middle'] = middle[-1]
                    result['BB_lower'] = lower[-1]
                elif indicator == 'SMA':
                    result['SMA_20'] = talib.SMA(df['close'].values, timeperiod=20)[-1]
                    result['SMA_50'] = talib.SMA(df['close'].values, timeperiod=50)[-1]
                elif indicator == 'EMA':
                    result['EMA_12'] = talib.EMA(df['close'].values, timeperiod=12)[-1]
                    result['EMA_26'] = talib.EMA(df['close'].values, timeperiod=26)[-1]
            
            return result
        except Exception as e:
            logger.error("Error calculating indicators", symbol=symbol, error=str(e))
            raise
    
    def get_open_orders(self) -> List[Dict[str, Any]]:
        """Get open orders"""
        try:
            orders = self.exchange.fetch_open_orders()
            return [order for order in orders]
        except Exception as e:
            logger.error("Error fetching open orders", error=str(e))
            raise
    
    def get_trade_history(self) -> List[Dict[str, Any]]:
        """Get trade history"""
        try:
            trades = self.exchange.fetch_my_trades(limit=100)
            return trades
        except Exception as e:
            logger.error("Error fetching trade history", error=str(e))
            raise
    
    def _validate_risk_limits(self, symbol: str, quantity: float, side: str):
        """Validate order against risk limits"""
        account = self.get_account_info()
        
        # Check position size
        if quantity * self._get_current_price(symbol) > self.config.MAX_POSITION_SIZE:
            raise ValueError(f"Position size exceeds maximum limit of {self.config.MAX_POSITION_SIZE}")
        
        # Check daily loss limit
        if account['daily_pnl'] <= -self.config.MAX_DAILY_LOSS:
            raise ValueError(f"Daily loss limit of {self.config.MAX_DAILY_LOSS} reached")
    
    def _get_current_price(self, symbol: str) -> float:
        """Get current price for a symbol"""
        ticker = self.exchange.fetch_ticker(symbol)
        return float(ticker['last'])
    
    def _get_average_entry_price(self, currency: str) -> float:
        """Calculate average entry price for a currency"""
        # This is a simplified version
        # In production, you would track entry prices from trades
        return 0.0
    
    def _calculate_total_pnl(self) -> float:
        """Calculate total P&L"""
        # Simplified calculation
        return 0.0
    
    def _calculate_daily_pnl(self) -> float:
        """Calculate daily P&L"""
        # Simplified calculation
        return 0.0
