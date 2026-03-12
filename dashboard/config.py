import os
from typing import Dict, Any
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Application configuration"""
    
    # Flask
    SECRET_KEY: str = os.getenv('SECRET_KEY', 'dev-secret-key')
    DEBUG: bool = os.getenv('DEBUG', 'False').lower() == 'true'
    
    # Server
    HOST: str = os.getenv('HOST', '0.0.0.0')
    PORT: int = int(os.getenv('PORT', 8080))
    
    # Trading
    TRADING_MODE: str = os.getenv('TRADING_MODE', 'paper')
    DEFAULT_EXCHANGE: str = os.getenv('DEFAULT_EXCHANGE', 'binance')
    DEFAULT_TIMEFRAME: str = os.getenv('DEFAULT_TIMEFRAME', '1h')
    
    # API Keys
    EXCHANGE_API_KEY: str = os.getenv('EXCHANGE_API_KEY', '')
    EXCHANGE_API_SECRET: str = os.getenv('EXCHANGE_API_SECRET', '')
    
    # Risk Management
    MAX_POSITION_SIZE: float = float(os.getenv('MAX_POSITION_SIZE', 1000))
    MAX_DAILY_LOSS: float = float(os.getenv('MAX_DAILY_LOSS', 500))
    STOP_LOSS_PERCENTAGE: float = float(os.getenv('STOP_LOSS_PERCENTAGE', 2))
    TAKE_PROFIT_PERCENTAGE: float = float(os.getenv('TAKE_PROFIT_PERCENTAGE', 5))
    
    # Database
    DATABASE_URL: str = os.getenv('DATABASE_URL', 'sqlite:///trading.db')
    REDIS_URL: str = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
    
    # Monitoring
    ENABLE_METRICS: bool = os.getenv('ENABLE_METRICS', 'True').lower() == 'true'
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    
    @classmethod
    def get_exchange_config(cls) -> Dict[str, Any]:
        """Get exchange configuration based on trading mode"""
        if cls.TRADING_MODE == 'paper':
            return {
                'apiKey': cls.EXCHANGE_API_KEY or 'paper_key',
                'secret': cls.EXCHANGE_API_SECRET or 'paper_secret',
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            }
        else:
            return {
                'apiKey': cls.EXCHANGE_API_KEY,
                'secret': cls.EXCHANGE_API_SECRET,
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            }


config = Config()
