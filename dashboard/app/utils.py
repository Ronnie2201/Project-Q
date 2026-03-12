import hashlib
import hmac
import time
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import json
import structlog
from functools import wraps
import pandas as pd
import numpy as np

logger = structlog.get_logger(__name__)

def validate_symbol(symbol: str) -> bool:
    """Validate trading symbol format"""
    if not symbol or '/' not in symbol:
        return False
    base, quote = symbol.split('/')
    return bool(base and quote)

def calculate_signature(secret: str, message: str) -> str:
    """Calculate HMAC SHA256 signature"""
    return hmac.new(
        secret.encode('utf-8'),
        message.encode('utf-8'),
        hashlib.sha256
    ).hexdigest()

def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """Decorator for retrying failed operations"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    logger.warning(f"Attempt {attempt + 1} failed", error=str(e))
                    if attempt < max_retries - 1:
                        time.sleep(delay * (2 ** attempt))  # Exponential backoff
            raise last_exception
        return wrapper
    return decorator

def format_currency(value: float, currency: str = 'USD') -> str:
    """Format currency value"""
    if currency == 'USD':
        return f"${value:,.2f}"
    elif currency == 'BTC':
        return f"₿{value:.8f}"
    else:
        return f"{value:,.2f} {currency}"

def format_percentage(value: float) -> str:
    """Format percentage value"""
    return f"{value:+.2f}%"

def format_timestamp(timestamp: datetime, fmt: str = '%Y-%m-%d %H:%M:%S') -> str:
    """Format timestamp"""
    return timestamp.strftime(fmt)

def parse_timestamp(timestamp_str: str) -> Optional[datetime]:
    """Parse timestamp string"""
    try:
        return datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
    except (ValueError, AttributeError):
        return None

def calculate_performance(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate trading performance metrics"""
    if not trades:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'profit_factor': 0,
            'sharpe_ratio': 0,
            'max_drawdown': 0,
            'total_pnl': 0,
            'avg_win': 0,
            'avg_loss': 0
        }
    
    df = pd.DataFrame(trades)
    
    # Ensure required columns exist
    required_columns = ['realizedPnl', 'cost', 'fee']
    for col in required_columns:
        if col not in df.columns:
            df[col] = 0
    
    # Calculate metrics
    winning_trades = df[df['realizedPnl'] > 0]
    losing_trades = df[df['realizedPnl'] < 0]
    
    total_trades = len(df)
    winning_trades_count = len(winning_trades)
    losing_trades_count = len(losing_trades)
    
    win_rate = (winning_trades_count / total_trades * 100) if total_trades > 0 else 0
    
    total_profit = winning_trades['realizedPnl'].sum() if not winning_trades.empty else 0
    total_loss = abs(losing_trades['realizedPnl'].sum()) if not losing_trades.empty else 0
    
    profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
    
    total_pnl = df['realizedPnl'].sum()
    
    avg_win = winning_trades['realizedPnl'].mean() if not winning_trades.empty else 0
    avg_loss = losing_trades['realizedPnl'].mean() if not losing_trades.empty else 0
    
    # Calculate cumulative returns for drawdown
    cumulative_returns = df['realizedPnl'].cumsum()
    running_max = cumulative_returns.expanding().max()
    drawdown = cumulative_returns - running_max
    max_drawdown = drawdown.min() if not drawdown.empty else 0
    
    # Sharpe ratio (simplified)
    returns = df['realizedPnl'].pct_change().dropna()
    sharpe_ratio = (returns.mean() / returns.std() * np.sqrt(252)) if len(returns) > 1 and returns.std() > 0 else 0
    
    return {
        'total_trades': total_trades,
        'winning_trades': winning_trades_count,
        'losing_trades': losing_trades_count,
        'win_rate': round(win_rate, 2),
        'profit_factor': round(profit_factor, 2),
        'sharpe_ratio': round(sharpe_ratio, 2),
        'max_drawdown': round(max_drawdown, 2),
        'total_pnl': round(total_pnl, 2),
        'total_profit': round(total_profit, 2),
        'total_loss': round(total_loss, 2),
        'avg_win': round(avg_win, 2),
        'avg_loss': round(avg_loss, 2),
        'best_trade': round(df['realizedPnl'].max(), 2) if not df.empty else 0,
        'worst_trade': round(df['realizedPnl'].min(), 2) if not df.empty else 0
    }

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safe division with default value on zero denominator"""
    return numerator / denominator if denominator != 0 else default

def generate_order_id(prefix: str = 'ORD') -> str:
    """Generate unique order ID"""
    timestamp = int(time.time() * 1000)
    random_str = hashlib.md5(str(time.time()).encode()).hexdigest()[:6].upper()
    return f"{prefix}_{timestamp}_{random_str}"

def mask_sensitive_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Mask sensitive data for logging"""
    masked = data.copy()
    sensitive_fields = ['apiKey', 'secret', 'password', 'token', 'privateKey']
    
    for field in sensitive_fields:
        if field in masked:
            value = str(masked[field])
            if len(value) > 4:
                masked[field] = value[:2] + '***' + value[-2:]
            else:
                masked[field] = '***'
    
    return masked
