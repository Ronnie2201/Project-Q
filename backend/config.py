
from typing import List, Optional, Dict, Any
from pydantic import BaseSettings, PostgresDsn, RedisDsn, validator
from pydantic.networks import AnyHttpUrl
import secrets
import json


class Settings(BaseSettings):
    """Application settings"""
    
    # Application
    APP_NAME: str = "Trading Backend"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False
    SECRET_KEY: str = secrets.token_urlsafe(32)
    API_V1_STR: str = "/api/v1"
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: List[AnyHttpUrl] = []
    
    @validator("CORS_ORIGINS", pre=True)
    def assemble_cors_origins(cls, v: str | List[str]) -> List[str] | str:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",")]
        elif isinstance(v, (list, str)):
            return v
        raise ValueError(v)
    
    # Database
    DATABASE_URL: PostgresDsn = "postgresql://user:password@localhost:5432/trading_db"
    DATABASE_POOL_SIZE: int = 20
    DATABASE_MAX_OVERFLOW: int = 40
    DATABASE_POOL_TIMEOUT: int = 30
    
    # Redis
    REDIS_URL: RedisDsn = "redis://localhost:6379/0"
    REDIS_MAX_CONNECTIONS: int = 100
    
    # Celery
    CELERY_BROKER_URL: RedisDsn = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: RedisDsn = "redis://localhost:6379/1"
    CELERY_TASK_SERIALIZER: str = "json"
    CELERY_RESULT_SERIALIZER: str = "json"
    CELERY_ACCEPT_CONTENT: List[str] = ["json"]
    CELERY_TIMEZONE: str = "UTC"
    CELERY_ENABLE_UTC: bool = True
    
    # ML Models
    ML_MODELS_DIR: str = "/app/models"
    MODEL_UPDATE_INTERVAL: int = 3600
    TRAINING_BATCH_SIZE: int = 32
    TRAINING_EPOCHS: int = 100
    PREDICTION_THRESHOLD: float = 0.7
    
    # Trading
    TRADING_MODE: str = "paper"
    DEFAULT_EXCHANGE: str = "binance"
    DEFAULT_TIMEFRAME: str = "1h"
    MAX_POSITION_SIZE: float = 1000
    MAX_DAILY_LOSS: float = 500
    STOP_LOSS_PERCENTAGE: float = 2
    TAKE_PROFIT_PERCENTAGE: float = 5
    
    # API Keys
    BINANCE_API_KEY: str = ""
    BINANCE_API_SECRET: str = ""
    COINBASE_API_KEY: str = ""
    COINBASE_API_SECRET: str = ""
    KRAKEN_API_KEY: str = ""
    KRAKEN_API_SECRET: str = ""
    
    # JWT
    JWT_SECRET_KEY: str = secrets.token_urlsafe(32)
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    
    # Monitoring
    PROMETHEUS_MULTIPROC_DIR: str = "/tmp/prometheus"
    ENABLE_METRICS: bool = True
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "/app/logs/app.log"
    
    # Feature Flags
    ENABLE_ML_PREDICTIONS: bool = True
    ENABLE_AUTOMATED_TRADING: bool = False
    ENABLE_EMAIL_NOTIFICATIONS: bool = False
    ENABLE_SMS_NOTIFICATIONS: bool = False
    
    # Email
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""
    EMAIL_FROM: str = "noreply@trading.com"
    
    # External Services
    ALPHA_VANTAGE_API_KEY: str = ""
    POLYGON_API_KEY: str = ""
    TWILIO_ACCOUNT_SID: str = ""
    TWILIO_AUTH_TOKEN: str = ""
    TWILIO_PHONE_NUMBER: str = ""
    
    # Security
    RATE_LIMIT_PER_MINUTE: int = 60
    API_KEY_HEADER: str = "X-API-Key"
    ENABLE_RATE_LIMITING: bool = True
    
    # Health Check
    HEALTH_CHECK_INTERVAL: int = 30
    HEALTH_CHECK_TIMEOUT: int = 5
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()


def get_db_config() -> Dict[str, Any]:
    """Get database configuration"""
    return {
        "url": str(settings.DATABASE_URL),
        "pool_size": settings.DATABASE_POOL_SIZE,
        "max_overflow": settings.DATABASE_MAX_OVERFLOW,
        "pool_timeout": settings.DATABASE_POOL_TIMEOUT,
    }


def get_redis_config() -> Dict[str, Any]:
    """Get Redis configuration"""
    return {
        "url": str(settings.REDIS_URL),
        "max_connections": settings.REDIS_MAX_CONNECTIONS,
    }


def get_celery_config() -> Dict[str, Any]:
    """Get Celery configuration"""
    return {
        "broker_url": str(settings.CELERY_BROKER_URL),
        "result_backend": str(settings.CELERY_RESULT_BACKEND),
        "task_serializer": settings.CELERY_TASK_SERIALIZER,
        "result_serializer": settings.CELERY_RESULT_SERIALIZER,
        "accept_content": settings.CELERY_ACCEPT_CONTENT,
        "timezone": settings.CELERY_TIMEZONE,
        "enable_utc": settings.CELERY_ENABLE_UTC,
    }


def get_exchange_config(exchange: str = None) -> Dict[str, Any]:
    """Get exchange configuration"""
    exchange = exchange or settings.DEFAULT_EXCHANGE
    
    configs = {
        "binance": {
            "apiKey": settings.BINANCE_API_KEY,
            "secret": settings.BINANCE_API_SECRET,
            "enableRateLimit": True,
            "options": {"defaultType": "spot"}
        },
        "coinbase": {
            "apiKey": settings.COINBASE_API_KEY,
            "secret": settings.COINBASE_API_SECRET,
            "enableRateLimit": True,
        },
        "kraken": {
            "apiKey": settings.KRAKEN_API_KEY,
            "secret": settings.KRAKEN_API_SECRET,
            "enableRateLimit": True,
        }
    }
    
    if settings.TRADING_MODE == "paper":
        config = configs.get(exchange, configs["binance"])
        config["apiKey"] = config["apiKey"] or "paper_key"
        config["secret"] = config["secret"] or "paper_secret"
        return config
    else:
        return configs.get(exchange, configs["binance"])


def get_jwt_config() -> Dict[str, Any]:
    """Get JWT configuration"""
    return {
        "secret_key": settings.JWT_SECRET_KEY,
        "algorithm": settings.JWT_ALGORITHM,
        "access_token_expire_minutes": settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES,
        "refresh_token_expire_days": settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS,
    }
