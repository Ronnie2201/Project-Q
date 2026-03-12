"""
Configuration management for the Trading API
"""
from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import validator, Field
import secrets

class Settings(BaseSettings):
    """Application settings"""
    
    # Application Settings
    app_name: str = Field(default="TradingAPI", env="APP_NAME")
    app_env: str = Field(default="development", env="APP_ENV")
    debug: bool = Field(default=False, env="DEBUG")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    secret_key: str = Field(default_factory=lambda: secrets.token_urlsafe(32), env="SECRET_KEY")
    
    # Server Settings
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8000, env="PORT")
    workers: int = Field(default=4, env="WORKERS")
    
    # CORS Settings
    cors_origins: List[str] = Field(default=["*"], env="CORS_ORIGINS")
    
    # Database Settings
    database_url: Optional[str] = Field(None, env="DATABASE_URL")
    database_pool_size: int = Field(default=20, env="DATABASE_POOL_SIZE")
    database_max_overflow: int = Field(default=40, env="DATABASE_MAX_OVERFLOW")
    
    # Redis Settings
    redis_url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    redis_pool_size: int = Field(default=20, env="REDIS_POOL_SIZE")
    
    # Trading API Settings
    trading_api_key: Optional[str] = Field(None, env="TRADING_API_KEY")
    trading_api_secret: Optional[str] = Field(None, env="TRADING_API_SECRET")
    trading_api_base_url: str = Field(default="https://api.binance.com", env="TRADING_API_BASE_URL")
    
    # Webhook Settings
    webhook_secret: Optional[str] = Field(None, env="WEBHOOK_SECRET")
    webhook_timeout: int = Field(default=30, env="WEBHOOK_TIMEOUT")
    
    # Message Broker
    celery_broker_url: str = Field(default="redis://localhost:6379/1", env="CELERY_BROKER_URL")
    celery_result_backend: str = Field(default="redis://localhost:6379/2", env="CELERY_RESULT_BACKEND")
    
    # Rate Limiting
    rate_limit_per_minute: int = Field(default=60, env="RATE_LIMIT_PER_MINUTE")
    rate_limit_per_hour: int = Field(default=1000, env="RATE_LIMIT_PER_HOUR")
    
    # Security
    api_key_header: str = Field(default="X-API-KEY", env="API_KEY_HEADER")
    jwt_algorithm: str = Field(default="HS256", env="JWT_ALGORITHM")
    access_token_expire_minutes: int = Field(default=30, env="ACCESS_TOKEN_EXPIRE_MINUTES")
    
    # External Services
    market_data_url: str = Field(default="https://api.binance.com/api/v3", env="MARKET_DATA_URL")
    order_execution_url: str = Field(default="https://api.binance.com/api/v3", env="ORDER_EXECUTION_URL")
    
    # Monitoring
    sentry_dsn: Optional[str] = Field(None, env="SENTRY_DSN")
    prometheus_port: int = Field(default=9090, env="PROMETHEUS_PORT")
    
    @validator("cors_origins", pre=True)
    def parse_cors_origins(cls, v):
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",")]
        return v
    
    @validator("app_env")
    def validate_app_env(cls, v):
        allowed_envs = ["development", "testing", "production"]
        if v not in allowed_envs:
            raise ValueError(f"APP_ENV must be one of {allowed_envs}")
        return v
    
    @property
    def is_production(self):
        return self.app_env == "production"
    
    @property
    def is_development(self):
        return self.app_env == "development"
    
    @property
    def is_testing(self):
        return self.app_env == "testing"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings()
