# Create models/__init__.py
"""
Database models for the trading backend
"""

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import declarative_base
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, JSON, Text, BigInteger
from sqlalchemy.sql import func
from datetime import datetime
import json

from config import settings, get_db_config

# Create async engine
db_config = get_db_config()
DATABASE_URL = db_config["url"]

engine = create_async_engine(
    DATABASE_URL,
    echo=settings.DEBUG,
    pool_size=db_config["pool_size"],
    max_overflow=db_config["max_overflow"],
    pool_timeout=db_config["pool_timeout"],
)

# Create session factory
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

# Create base class
Base = declarative_base()

# Dependency to get DB session
async def get_db_session():
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

async def init_db():
    """Initialize database tables"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

# Models
class User(Base):
    """User model"""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True)
    is_superuser = Column(Boolean, default=False)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

class APIKey(Base):
    """API Key model"""
    __tablename__ = "api_keys"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    key = Column(String(255), unique=True, index=True, nullable=False)
    name = Column(String(100))
    permissions = Column(JSON, default=lambda: [])
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=func.now())
    expires_at = Column(DateTime, nullable=True)

class Trade(Base):
    """Trade model"""
    __tablename__ = "trades"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    exchange = Column(String(50), nullable=False)
    symbol = Column(String(50), nullable=False, index=True)
    side = Column(String(10), nullable=False)  # buy/sell
    order_type = Column(String(20), nullable=False)  # market/limit/stop
    quantity = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    status = Column(String(20), nullable=False, index=True)  # open/filled/cancelled
    exchange_order_id = Column(String(100), nullable=True, index=True)
    created_at = Column(DateTime, default=func.now(), index=True)
    filled_at = Column(DateTime, nullable=True)
    metadata = Column(JSON, default=lambda: {})

class Position(Base):
    """Position model"""
    __tablename__ = "positions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    exchange = Column(String(50), nullable=False)
    symbol = Column(String(50), nullable=False, index=True)
    quantity = Column(Float, nullable=False)
    entry_price = Column(Float, nullable=False)
    current_price = Column(Float, nullable=False)
    unrealized_pnl = Column(Float, nullable=False)
    unrealized_pnl_percent = Column(Float, nullable=False)
    created_at = Column(DateTime, default=func.now(), index=True)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

class MLModel(Base):
    """ML Model metadata"""
    __tablename__ = "ml_models"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), unique=True, nullable=False)
    version = Column(String(50), nullable=False)
    model_type = Column(String(50), nullable=False)  # classification/regression
    algorithm = Column(String(100), nullable=False)  # xgboost/lstm/etc
    status = Column(String(20), nullable=False, default="active")  # active/inactive/training
    accuracy = Column(Float, nullable=True)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    f1_score = Column(Float, nullable=True)
    features = Column(JSON, nullable=False)  # List of feature names
    hyperparameters = Column(JSON, nullable=True)
    file_path = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    trained_at = Column(DateTime, nullable=True)

class Prediction(Base):
    """Prediction results"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(Integer, nullable=False, index=True)
    symbol = Column(String(50), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    prediction = Column(JSON, nullable=False)  # {signal: buy/sell/hold, confidence: 0.95}
    features = Column(JSON, nullable=False)  # Input features used
    actual_result = Column(JSON, nullable=True)  # Actual outcome for backtesting
    created_at = Column(DateTime, default=func.now())

class MarketData(Base):
    """Market data cache"""
    __tablename__ = "market_data"
    
    id = Column(Integer, primary_key=True, index=True)
    exchange = Column(String(50), nullable=False, index=True)
    symbol = Column(String(50), nullable=False, index=True)
    timeframe = Column(String(10), nullable=False)  # 1m, 5m, 1h, etc
    timestamp = Column(DateTime, nullable=False, index=True)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    indicators = Column(JSON, nullable=True)  # Calculated indicators
    created_at = Column(DateTime, default=func.now())

class TradingStrategy(Base):
    """Trading strategy configuration"""
    __tablename__ = "trading_strategies"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    name = Column(String(100), nullable=False)
    description = Column(Text, nullable=True)
    is_active = Column(Boolean, default=True)
    symbols = Column(JSON, nullable=False)  # List of symbols to trade
    timeframes = Column(JSON, nullable=False)  # List of timeframes
    indicators = Column(JSON, nullable=False)  # Indicators to use
    model_id = Column(Integer, nullable=True)  # Associated ML model
    risk_per_trade = Column(Float, nullable=False, default=1.0)  # % of capital
    max_positions = Column(Integer, nullable=False, default=5)
    stop_loss = Column(Float, nullable=False, default=2.0)  # %
    take_profit = Column(Float, nullable=False, default=5.0)  # %
    parameters = Column(JSON, nullable=True)  # Strategy-specific parameters
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

class BacktestResult(Base):
    """Backtest results"""
    __tablename__ = "backtest_results"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    strategy_id = Column(Integer, nullable=False, index=True)
    name = Column(String(100), nullable=False)
    symbol = Column(String(50), nullable=False)
    timeframe = Column(String(10), nullable=False)
    start_date = Column(DateTime, nullable=False)
    end_date = Column(DateTime, nullable=False)
    initial_capital = Column(Float, nullable=False)
    final_capital = Column(Float, nullable=False)
    total_return = Column(Float, nullable=False)  # %
    sharpe_ratio = Column(Float, nullable=True)
    max_drawdown = Column(Float, nullable=True)  # %
    win_rate = Column(Float, nullable=True)  # %
    total_trades = Column(Integer, nullable=False)
    winning_trades = Column(Integer, nullable=False)
    losing_trades = Column(Integer, nullable=False)
    metrics = Column(JSON, nullable=True)  # Additional metrics
    created_at = Column(DateTime, default=func.now())

class Notification(Base):
    """Notifications"""
    __tablename__ = "notifications"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)
    type = Column(String(50), nullable=False)  # trade/alert/system
    title = Column(String(255), nullable=False)
    message = Column(Text, nullable=False)
    data = Column(JSON, nullable=True)
    is_read = Column(Boolean, default=False)
    created_at = Column(DateTime, default=func.now(), index=True)

# Export models
__all__ = [
    "Base",
    "get_db_session",
    "init_db",
    "User",
    "APIKey",
    "Trade",
    "Position",
    "MLModel",
    "Prediction",
    "MarketData",
    "TradingStrategy",
    "BacktestResult",
    "Notification",
]

