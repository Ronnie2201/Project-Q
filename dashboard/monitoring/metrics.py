"""
Monitoring and metrics collection for trading dashboard
"""
from prometheus_client import Counter, Gauge, Histogram, Summary, generate_latest
from prometheus_client import make_wsgi_app
from werkzeug.middleware.dispatcher import DispatcherMiddleware
import time
from flask import Response
import structlog

logger = structlog.get_logger(__name__)

# Define metrics
trading_metrics = {}

def setup_metrics(app):
    """Setup Prometheus metrics for the trading dashboard"""
    
    # Trading metrics
    trading_metrics['trades_total'] = Counter(
        'trading_trades_total',
        'Total number of trades',
        ['symbol', 'side']
    )
    
    trading_metrics['orders_total'] = Counter(
        'trading_orders_total',
        'Total number of orders',
        ['symbol', 'side', 'type', 'status']
    )
    
    trading_metrics['positions_open'] = Gauge(
        'trading_positions_open',
        'Number of open positions',
        ['symbol']
    )
    
    trading_metrics['position_value'] = Gauge(
        'trading_position_value',
        'Current value of positions',
        ['symbol']
    )
    
    trading_metrics['pnl_total'] = Gauge(
        'trading_pnl_total',
        'Total profit and loss'
    )
    
    trading_metrics['pnl_daily'] = Gauge(
        'trading_pnl_daily',
        'Daily profit and loss'
    )
    
    trading_metrics['account_balance'] = Gauge(
        'trading_account_balance',
        'Account balance in quote currency'
    )
    
    trading_metrics['account_equity'] = Gauge(
        'trading_account_equity',
        'Account equity including unrealized P&L'
    )
    
    # Performance metrics
    trading_metrics['trade_duration'] = Histogram(
        'trading_trade_duration_seconds',
        'Duration of trades in seconds',
        buckets=(0.1, 0.5, 1, 5, 10, 30, 60, 300, 600)
    )
    
    trading_metrics['order_execution_time'] = Summary(
        'trading_order_execution_time_seconds',
        'Time taken to execute orders'
    )
    
    trading_metrics['api_response_time'] = Histogram(
        'trading_api_response_time_seconds',
        'Response time of API calls',
        ['endpoint', 'method'],
        buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5)
    )
    
    # System metrics
    trading_metrics['active_connections'] = Gauge(
        'trading_active_connections',
        'Number of active WebSocket connections'
    )
    
    trading_metrics['http_requests_total'] = Counter(
        'trading_http_requests_total',
        'Total HTTP requests',
        ['method', 'endpoint', 'status']
    )
    
    trading_metrics['http_request_duration'] = Histogram(
        'trading_http_request_duration_seconds',
        'HTTP request duration in seconds',
        ['endpoint'],
        buckets=(0.01, 0.05, 0.1, 0.5, 1, 2, 5)
    )
    
    # Error metrics
    trading_metrics['errors_total'] = Counter(
        'trading_errors_total',
        'Total number of errors',
        ['type', 'severity']
    )
    
    # Risk metrics
    trading_metrics['risk_exposure'] = Gauge(
        'trading_risk_exposure',
        'Current risk exposure percentage'
    )
    
    trading_metrics['max_drawdown'] = Gauge(
        'trading_max_drawdown',
        'Maximum drawdown percentage'
    )
    
    trading_metrics['sharpe_ratio'] = Gauge(
        'trading_sharpe_ratio',
        'Sharpe ratio'
    )
    
    # Market metrics
    trading_metrics['market_volume'] = Gauge(
        'trading_market_volume',
        'Market volume',
        ['symbol']
    )
    
    trading_metrics['market_spread'] = Gauge(
        'trading_market_spread',
        'Market spread percentage',
        ['symbol']
    )
    
    # Add metrics endpoint
    app.wsgi_app = DispatcherMiddleware(app.wsgi_app, {
        '/metrics': make_wsgi_app()
    })
    
    logger.info("Metrics setup completed")

def record_trade(symbol: str, side: str, quantity: float, price: float, pnl: float):
    """Record a trade in metrics"""
    trading_metrics['trades_total'].labels(symbol=symbol, side=side).inc()
    
    # Update P&L metrics
    current_pnl = trading_metrics['pnl_total']._value.get() or 0
    trading_metrics['pnl_total'].set(current_pnl + pnl)
    
    logger.info("Trade recorded in metrics", symbol=symbol, side=side, pnl=pnl)

def record_order(symbol: str, side: str, order_type: str, status: str, quantity: float, price: float):
    """Record an order in metrics"""
    trading_metrics['orders_total'].labels(
        symbol=symbol,
        side=side,
        type=order_type,
        status=status
    ).inc()
    
    logger.debug("Order recorded in metrics", symbol=symbol, side=side, status=status)

def update_position_metrics(symbol: str, quantity: float, current_price: float, unrealized_pnl: float):
    """Update position-related metrics"""
    trading_metrics['positions_open'].labels(symbol=symbol).set(quantity)
    trading_metrics['position_value'].labels(symbol=symbol).set(quantity * current_price)

def update_account_metrics(balance: float, equity: float, daily_pnl: float):
    """Update account-related metrics"""
    trading_metrics['account_balance'].set(balance)
    trading_metrics['account_equity'].set(equity)
    trading_metrics['pnl_daily'].set(daily_pnl)

def update_performance_metrics(win_rate: float, sharpe_ratio: float, max_drawdown: float):
    """Update performance metrics"""
    trading_metrics['sharpe_ratio'].set(sharpe_ratio)
    trading_metrics['max_drawdown'].set(max_drawdown)

def update_market_metrics(symbol: str, volume: float, spread_percent: float):
    """Update market data metrics"""
    trading_metrics['market_volume'].labels(symbol=symbol).set(volume)
    trading_metrics['market_spread'].labels(symbol=symbol).set(spread_percent)

def record_error(error_type: str, severity: str = 'medium', message: str = ''):
    """Record an error in metrics"""
    trading_metrics['errors_total'].labels(type=error_type, severity=severity).inc()
    logger.error(f"Error recorded: {message}", type=error_type, severity=severity)

def record_api_call(endpoint: str, method: str, duration: float, status: int = 200):
    """Record API call metrics"""
    trading_metrics['http_requests_total'].labels(
        method=method,
        endpoint=endpoint,
        status=status
    ).inc()
    
    trading_metrics['http_request_duration'].labels(endpoint=endpoint).observe(duration)
    
    if status >= 400:
        record_error('api_error', 'low' if status < 500 else 'high', f'HTTP {status}')

def update_connection_metrics(active_connections: int):
    """Update WebSocket connection metrics"""
    trading_metrics['active_connections'].set(active_connections)

def update_risk_metrics(exposure_percent: float):
    """Update risk exposure metrics"""
    trading_metrics['risk_exposure'].set(exposure_percent)

# Context managers for timing
class Timer:
    """Context manager for timing operations"""
    
    def __init__(self, metric, **labels):
        self.metric = metric
        self.labels = labels
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        if hasattr(self.metric, 'observe'):
            self.metric.observe(duration)
        elif hasattr(self.metric, 'set'):
            self.metric.set(duration)

class APITimer:
    """Context manager for timing API calls"""
    
    def __init__(self, endpoint: str, method: str):
        self.endpoint = endpoint
        self.method = method
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        record_api_call(self.endpoint, self.method, duration)

# Decorator for recording function execution time
def record_execution_time(metric):
    """Decorator to record function execution time"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            with Timer(metric):
                return func(*args, **kwargs)
        return wrapper
    return decorator

# Custom metrics endpoint for health checks
def create_health_check_response():
    """Create a health check response with metrics"""
    health_data = {
        'status': 'healthy',
        'metrics': {
            'trades_total': trading_metrics['trades_total']._value.get() if 'trades_total' in trading_metrics else 0,
            'positions_open': trading_metrics['positions_open']._value.get() if 'positions_open' in trading_metrics else 0,
            'active_connections': trading_metrics['active_connections']._value.get() if 'active_connections' in trading_metrics else 0,
        },
        'timestamp': time.time()
    }
    return health_data

