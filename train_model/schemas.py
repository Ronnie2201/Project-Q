"""
Schema Definitions
Pydantic schemas for API requests/responses
"""
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from pydantic import BaseModel, Field, validator
import numpy as np


class PredictionRequest(BaseModel):
    """Schema for prediction requests"""
    
    features: List[float] = Field(
        ...,
        description="List of feature values for prediction",
        example=[0.5, 0.3, 0.2, 0.1, 0.4]
    )
    
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata for the prediction"
    )
    
    @validator('features')
    def validate_features(cls, v):
        """Validate that features are not empty"""
        if len(v) == 0:
            raise ValueError("Features list cannot be empty")
        return v


class PredictionResponse(BaseModel):
    """Schema for prediction responses"""
    
    prediction: float = Field(
        ...,
        description="Predicted value",
        example=0.75
    )
    
    confidence: Optional[float] = Field(
        None,
        description="Confidence score for the prediction",
        ge=0.0,
        le=1.0,
        example=0.85
    )
    
    signal: str = Field(
        ...,
        description="Trading signal (BUY/SELL/HOLD)",
        example="BUY"
    )
    
    timestamp: str = Field(
        ...,
        description="Timestamp of the prediction",
        example="2024-01-01T12:00:00Z"
    )
    
    model_version: str = Field(
        ...,
        description="Version of the model used",
        example="1.0.0"
    )


class ModelInfo(BaseModel):
    """Schema for model information"""
    
    name: str = Field(..., description="Name of the model")
    model_type: str = Field(..., description="Type of the model")
    loaded_at: str = Field(..., description="When the model was loaded")
    version: str = Field(..., description="Model version")
    features: List[str] = Field(
        default_factory=list,
        description="List of feature names"
    )


class HealthCheck(BaseModel):
    """Schema for health check response"""
    
    status: str = Field(..., description="Health status", example="healthy")
    timestamp: str = Field(..., description="Current timestamp")
    model_count: int = Field(..., description="Number of loaded models")


class TrainingRequest(BaseModel):
    """Schema for training requests"""
    
    model_type: str = Field(
        ...,
        description="Type of model to train",
        example="xgboost"
    )
    
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Model parameters"
    )
    
    training_data: Dict[str, List[float]] = Field(
        ...,
        description="Training data with features and target"
    )


class TrainingResponse(BaseModel):
    """Schema for training responses"""
    
    model_id: str = Field(..., description="ID of the trained model")
    training_time: float = Field(..., description="Training time in seconds")
    metrics: Dict[str, float] = Field(..., description="Training metrics")
    status: str = Field(..., description="Training status")


class BacktestRequest(BaseModel):
    """Schema for backtesting requests"""
    
    model_name: str = Field(..., description="Name of the model to backtest")
    initial_capital: float = Field(
        10000.0,
        description="Initial capital for backtesting",
        ge=0.0
    )
    
    transaction_cost: float = Field(
        0.001,
        description="Transaction cost as percentage",
        ge=0.0,
        le=1.0
    )
    
    start_date: Optional[str] = Field(
        None,
        description="Start date for backtesting (YYYY-MM-DD)"
    )
    
    end_date: Optional[str] = Field(
        None,
        description="End date for backtesting (YYYY-MM-DD)"
    )


class BacktestResponse(BaseModel):
    """Schema for backtesting responses"""
    
    total_return: float = Field(..., description="Total return in percentage")
    sharpe_ratio: float = Field(..., description="Sharpe ratio")
    max_drawdown: float = Field(..., description="Maximum drawdown in percentage")
    volatility: float = Field(..., description="Annualized volatility in percentage")
    win_rate: float = Field(..., description="Win rate in percentage")
    profit_factor: float = Field(..., description="Profit factor")
    total_trades: int = Field(..., description="Total number of trades")
    equity_curve: List[Dict[str, float]] = Field(
        ...,
        description="Equity curve over time"
    )


class FeatureImportance(BaseModel):
    """Schema for feature importance"""
    
    feature: str = Field(..., description="Feature name")
    importance: float = Field(..., description="Importance score")


class ModelMetrics(BaseModel):
    """Schema for model metrics"""
    
    model_name: str = Field(..., description="Name of the model")
    timestamp: str = Field(..., description="When metrics were calculated")
    
    # Regression metrics
    mse: Optional[float] = Field(None, description="Mean Squared Error")
    rmse: Optional[float] = Field(None, description="Root Mean Squared Error")
    mae: Optional[float] = Field(None, description="Mean Absolute Error")
    r2: Optional[float] = Field(None, description="R-squared score")
    mape: Optional[float] = Field(None, description="Mean Absolute Percentage Error")
    
    # Trading metrics
    return_correlation: Optional[float] = Field(None, description="Return correlation")
    direction_accuracy: Optional[float] = Field(None, description="Direction accuracy")
    actual_sharpe: Optional[float] = Field(None, description="Actual Sharpe ratio")
    predicted_sharpe: Optional[float] = Field(None, description="Predicted Sharpe ratio")
    information_ratio: Optional[float] = Field(None, description="Information ratio")
    
    # Backtest metrics
    backtest_return: Optional[float] = Field(None, description="Backtest return")
    backtest_sharpe: Optional[float] = Field(None, description="Backtest Sharpe ratio")
    backtest_max_drawdown: Optional[float] = Field(None, description="Backtest max drawdown")
    
    # Feature importances
    feature_importances: List[FeatureImportance] = Field(
        default_factory=list,
        description="Feature importances"
    )


class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction requests"""
    
    model_name: str = Field(..., description="Name of the model")
    features_list: List[List[float]] = Field(
        ...,
        description="List of feature lists for batch prediction"
    )
    
    @validator('features_list')
    def validate_features_list(cls, v):
        """Validate batch features"""
        if len(v) == 0:
            raise ValueError("Features list cannot be empty")
        
        # Check that all feature lists have the same length
        feature_lengths = [len(features) for features in v]
        if len(set(feature_lengths)) > 1:
            raise ValueError("All feature lists must have the same length")
        
        return v


class BatchPredictionResponse(BaseModel):
    """Schema for batch prediction responses"""
    
    predictions: List[Dict[str, Any]] = Field(
        ...,
        description="List of prediction results"
    )
    
    count: int = Field(..., description="Number of predictions")
    model: str = Field(..., description="Model used for predictions")
    timestamp: str = Field(..., description="Timestamp of the predictions")


class OptimizationRequest(BaseModel):
    """Schema for hyperparameter optimization requests"""
    
    model_type: str = Field(..., description="Type of model to optimize")
    n_trials: int = Field(
        50,
        description="Number of optimization trials",
        ge=1,
        le=1000
    )
    
    cv_splits: int = Field(
        3,
        description="Number of cross-validation splits",
        ge=2,
        le=10
    )
    
    timeout: Optional[int] = Field(
        None,
        description="Optimization timeout in seconds"
    )


class OptimizationResponse(BaseModel):
    """Schema for optimization responses"""
    
    study_id: str = Field(..., description="ID of the optimization study")
    best_value: float = Field(..., description="Best objective value found")
    best_params: Dict[str, Any] = Field(..., description="Best parameters found")
    n_trials: int = Field(..., description="Number of trials completed")
    duration: float = Field(..., description="Optimization duration in seconds")


class ErrorResponse(BaseModel):
    """Schema for error responses"""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(..., description="When the error occurred")


# Data validation schemas
class MarketData(BaseModel):
    """Schema for market data"""
    
    timestamp: datetime = Field(..., description="Timestamp of the data")
    open: float = Field(..., description="Opening price", ge=0)
    high: float = Field(..., description="Highest price", ge=0)
    low: float = Field(..., description="Lowest price", ge=0)
    close: float = Field(..., description="Closing price", ge=0)
    volume: float = Field(..., description="Trading volume", ge=0)
    
    @validator('high')
    def validate_high(cls, v, values):
        """Validate that high is >= low and >= open"""
        if 'low' in values and v < values['low']:
            raise ValueError("High price must be >= low price")
        if 'open' in values and v < values['open']:
            raise ValueError("High price must be >= open price")
        return v
    
    @validator('low')
    def validate_low(cls, v, values):
        """Validate that low is <= high and <= open"""
        if 'high' in values and v > values['high']:
            raise ValueError("Low price must be <= high price")
        if 'open' in values and v > values['open']:
            raise ValueError("Low price must be <= open price")
        return v


class FeatureData(BaseModel):
    """Schema for feature data"""
    
    timestamp: datetime = Field(..., description="Timestamp of the features")
    features: Dict[str, float] = Field(
        ...,
        description="Dictionary of feature names and values"
    )
    target: Optional[float] = Field(None, description="Target value if available")


class TradingSignal(BaseModel):
    """Schema for trading signals"""
    
    timestamp: datetime = Field(..., description="Signal timestamp")
    symbol: str = Field(..., description="Trading symbol")
    signal: str = Field(..., description="Signal type (BUY/SELL/HOLD)")
    confidence: float = Field(
        ...,
        description="Signal confidence",
        ge=0.0,
        le=1.0
    )
    
    price: Optional[float] = Field(None, description="Current price")
    volume: Optional[float] = Field(None, description="Suggested volume")
    stop_loss: Optional[float] = Field(None, description="Stop loss price")
    take_profit: Optional[float] = Field(None, description="Take profit price")
    
    @validator('signal')
    def validate_signal(cls, v):
        """Validate signal type"""
        if v not in ['BUY', 'SELL', 'HOLD']:
            raise ValueError("Signal must be BUY, SELL, or HOLD")
        return 
