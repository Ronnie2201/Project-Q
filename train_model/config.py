"""
Configuration management for the Trading Model Trainer
"""
from typing import List, Optional, Dict, Any, Union
from pydantic_settings import BaseSettings
from pydantic import validator, Field, field_validator
import json

class ModelTrainingConfig(BaseSettings):
    """Configuration for model training"""
    
    # Application Settings
    app_name: str = Field(default="TradingModelTrainer", env="APP_NAME")
    app_env: str = Field(default="development", env="APP_ENV")
    debug: bool = Field(default=False, env="DEBUG")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    # Service Configuration
    service_type: str = Field(default="training", env="SERVICE_TYPE")
    host: str = Field(default="0.0.0.0", env="HOST")
    port: int = Field(default=8001, env="PORT")
    workers: int = Field(default=4, env="WORKERS")
    
    # Database Settings
    database_url: Optional[str] = Field(None, env="DATABASE_URL")
    mlflow_database_url: Optional[str] = Field(None, env="MLFLOW_DATABASE_URL")
    
    # Redis Settings
    redis_url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    redis_model_cache_db: int = Field(default=1, env="REDIS_MODEL_CACHE_DB")
    
    # Storage Settings
    minio_endpoint: Optional[str] = Field(None, env="MINIO_ENDPOINT")
    minio_access_key: Optional[str] = Field(None, env="MINIO_ACCESS_KEY")
    minio_secret_key: Optional[str] = Field(None, env="MINIO_SECRET_KEY")
    minio_bucket_name: str = Field(default="trading-models", env="MINIO_BUCKET_NAME")
    s3_endpoint_url: Optional[str] = Field(None, env="S3_ENDPOINT_URL")
    
    # MLFlow Settings
    mlflow_tracking_uri: str = Field(default="http://localhost:5000", env="MLFLOW_TRACKING_URI")
    mlflow_registry_uri: Optional[str] = Field(None, env="MLFLOW_REGISTRY_URI")
    mlflow_s3_endpoint_url: Optional[str] = Field(None, env="MLFLOW_S3_ENDPOINT_URL")
    mlflow_artifact_root: Optional[str] = Field(None, env="MLFLOW_ARTIFACT_ROOT")
    
    # Model Training Settings
    training_data_path: str = Field(default="data/processed/training_data.parquet", env="TRAINING_DATA_PATH")
    validation_data_path: str = Field(default="data/processed/validation_data.parquet", env="VALIDATION_DATA_PATH")
    test_data_path: str = Field(default="data/processed/test_data.parquet", env="TEST_DATA_PATH")
    model_save_path: str = Field(default="data/models/", env="MODEL_SAVE_PATH")
    feature_save_path: str = Field(default="data/features/", env="FEATURE_SAVE_PATH")
    
    # Trading Data Settings
    trading_data_source: str = Field(default="binance", env="TRADING_DATA_SOURCE")
    trading_api_key: Optional[str] = Field(None, env="TRADING_API_KEY")
    trading_api_secret: Optional[str] = Field(None, env="TRADING_API_SECRET")
    trading_api_base_url: str = Field(default="https://api.binance.com", env="TRADING_API_BASE_URL")
    
    # Feature Engineering
    lookback_window: int = Field(default=100, env="LOOKBACK_WINDOW")
    forecast_horizon: int = Field(default=10, env="FORECAST_HORIZON")
    feature_windows: List[int] = Field(default=[5, 10, 20, 50, 100], env="FEATURE_WINDOWS")
    target_column: str = Field(default="returns_10", env="TARGET_COLUMN")
    prediction_threshold: float = Field(default=0.6, env="PREDICTION_THRESHOLD")
    
    # Model Hyperparameters
    xgboost_params: Dict[str, Any] = Field(default={"max_depth": 6, "n_estimators": 100, "learning_rate": 0.1}, env="XGBOOST_PARAMS")
    lstm_params: Dict[str, Any] = Field(default={"units": 50, "layers": 2, "dropout": 0.2}, env="LSTM_PARAMS")
    transformer_params: Dict[str, Any] = Field(default={"d_model": 64, "nhead": 8, "num_layers": 3}, env="TRANSFORMER_PARAMS")
    
    # Training Settings
    train_test_split: float = Field(default=0.8, env="TRAIN_TEST_SPLIT")
    validation_split: float = Field(default=0.1, env="VALIDATION_SPLIT")
    batch_size: int = Field(default=32, env="BATCH_SIZE")
    epochs: int = Field(default=100, env="EPOCHS")
    early_stopping_patience: int = Field(default=10, env="EARLY_STOPPING_PATIENCE")
    learning_rate: float = Field(default=0.001, env="LEARNING_RATE")
    
    # Monitoring
    wandb_api_key: Optional[str] = Field(None, env="WANDB_API_KEY")
    comet_api_key: Optional[str] = Field(None, env="COMET_API_KEY")
    sentry_dsn: Optional[str] = Field(None, env="SENTRY_DSN")
    
    # Model Serving
    model_serving_port: int = Field(default=8001, env="MODEL_SERVING_PORT")
    model_cache_size: int = Field(default=10, env="MODEL_CACHE_SIZE")
    model_update_interval: int = Field(default=3600, env="MODEL_UPDATE_INTERVAL")
    prediction_timeout: int = Field(default=30, env="PREDICTION_TIMEOUT")
    
    @field_validator('feature_windows', mode='before')
    @classmethod
    def parse_feature_windows(cls, v):
        if isinstance(v, str):
            return json.loads(v)
        return v
    
    @field_validator('xgboost_params', 'lstm_params', 'transformer_params', mode='before')
    @classmethod
    def parse_model_params(cls, v):
        if isinstance(v, str):
            return json.loads(v)
        return v
    
    @field_validator('trading_data_source')
    @classmethod
    def validate_data_source(cls, v):
        allowed_sources = ['binance', 'kucoin', 'coinbase', 'alpaca', 'yahoo', 'polygon']
        if v not in allowed_sources:
            raise ValueError(f"Data source must be one of {allowed_sources}")
        return v
    
    @property
    def is_production(self):
        return self.app_env == "production"
    
    @property
    def is_development(self):
        return self.app_env == "development"
    
    @property
    def is_training_service(self):
        return self.service_type == "training"
    
    @property
    def is_serving_service(self):
        return self.service_type == "serving"
    
    @property
    def use_s3_storage(self):
        return bool(self.minio_endpoint or self.s3_endpoint_url)
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global config instance
config = ModelTrainingConfig()
