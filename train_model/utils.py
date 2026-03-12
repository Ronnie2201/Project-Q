"""
Utility Module
Common utility functions for the trading application
"""
import logging
import json
import pickle
import yaml
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional, Union
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import warnings
import sys
import os

warnings.filterwarnings('ignore')


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Create console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        
        # Create file handler
        from config import Config
        config = Config()
        log_file = config.LOGS_PATH / f"{name}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        
        # Add handlers
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        logger.setLevel(level)
    
    return logger


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    if config_path is None:
        from config import Config
        return Config().__dict__
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger = setup_logging(__name__)
        logger.error(f"Error loading config: {str(e)}")
        return {}


def save_artifacts(data: Any, name: str, base_path: Path = None):
    """
    Save artifacts (models, data, etc.) to disk
    
    Args:
        data: Data to save
        name: Name of the artifact
        base_path: Base path for saving
    """
    try:
        if base_path is None:
            from config import Config
            config = Config()
            base_path = config.ARTIFACTS_PATH
        
        base_path.mkdir(parents=True, exist_ok=True)
        
        # Determine file extension based on data type
        if isinstance(data, pd.DataFrame):
            file_path = base_path / f"{name}.parquet"
            data.to_parquet(file_path)
        elif isinstance(data, np.ndarray):
            file_path = base_path / f"{name}.npy"
            np.save(file_path, data)
        elif hasattr(data, 'save'):
            # For models with save method
            file_path = base_path / f"{name}.pkl"
            data.save(file_path)
        else:
            file_path = base_path / f"{name}.pkl"
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)
        
        logger = setup_logging(__name__)
        logger.info(f"Artifact saved to {file_path}")
        
    except Exception as e:
        logger = setup_logging(__name__)
        logger.error(f"Error saving artifacts: {str(e)}")


def load_artifacts(name: str, base_path: Path = None) -> Any:
    """
    Load artifacts from disk
    
    Args:
        name: Name of the artifact
        base_path: Base path for loading
        
    Returns:
        Loaded artifact
    """
    try:
        if base_path is None:
            from config import Config
            config = Config()
            base_path = config.ARTIFACTS_PATH
        
        # Try different file extensions
        extensions = ['.parquet', '.npy', '.pkl', '.joblib']
        
        for ext in extensions:
            file_path = base_path / f"{name}{ext}"
            if file_path.exists():
                if ext == '.parquet':
                    return pd.read_parquet(file_path)
                elif ext == '.npy':
                    return np.load(file_path, allow_pickle=True)
                elif ext in ['.pkl', '.joblib']:
                    with open(file_path, 'rb') as f:
                        return pickle.load(f)
        
        raise FileNotFoundError(f"No artifact found for {name}")
        
    except Exception as e:
        logger = setup_logging(__name__)
        logger.error(f"Error loading artifacts: {str(e)}")
        return None


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0,
                          annualization: int = 252) -> float:
    """
    Calculate Sharpe ratio
    
    Args:
        returns: Series of returns
        risk_free_rate: Risk-free rate
        annualization: Annualization factor
        
    Returns:
        Sharpe ratio
    """
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate / annualization
    sharpe = np.sqrt(annualization) * excess_returns.mean() / returns.std()
    
    return sharpe


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """
    Calculate maximum drawdown
    
    Args:
        equity_curve: Series of equity values
        
    Returns:
        Maximum drawdown (positive number)
    """
    rolling_max = equity_curve.cummax()
    drawdown = (rolling_max - equity_curve) / rolling_max
    return drawdown.max()


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0,
                           annualization: int = 252) -> float:
    """
    Calculate Sortino ratio
    
    Args:
        returns: Series of returns
        risk_free_rate: Risk-free rate
        annualization: Annualization factor
        
    Returns:
        Sortino ratio
    """
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate / annualization
    downside_returns = returns[returns < 0]
    
    if len(downside_returns) == 0:
        return float('inf')
    
    downside_std = downside_returns.std()
    sortino = np.sqrt(annualization) * excess_returns.mean() / downside_std
    
    return sortino


def calculate_calmar_ratio(returns: pd.Series, equity_curve: pd.Series,
                          annualization: int = 252) -> float:
    """
    Calculate Calmar ratio
    
    Args:
        returns: Series of returns
        equity_curve: Series of equity values
        annualization: Annualization factor
        
    Returns:
        Calmar ratio
    """
    if len(returns) == 0:
        return 0.0
    
    max_drawdown = calculate_max_drawdown(equity_curve)
    
    if max_drawdown == 0:
        return float('inf')
    
    annual_return = returns.mean() * annualization
    calmar = annual_return / max_drawdown
    
    return calmar


def calculate_beta(portfolio_returns: pd.Series, market_returns: pd.Series) -> float:
    """
    Calculate beta coefficient
    
    Args:
        portfolio_returns: Portfolio returns
        market_returns: Market returns
        
    Returns:
        Beta coefficient
    """
    if len(portfolio_returns) == 0 or len(market_returns) == 0:
        return 0.0
    
    # Align indices
    common_idx = portfolio_returns.index.intersection(market_returns.index)
    if len(common_idx) == 0:
        return 0.0
    
    portfolio_aligned = portfolio_returns.loc[common_idx]
    market_aligned = market_returns.loc[common_idx]
    
    covariance = portfolio_aligned.cov(market_aligned)
    market_variance = market_aligned.var()
    
    if market_variance == 0:
        return 0.0
    
    beta = covariance / market_variance
    return beta


def calculate_alpha(portfolio_returns: pd.Series, market_returns: pd.Series,
                   risk_free_rate: float = 0.0, annualization: int = 252) -> float:
    """
    Calculate alpha
    
    Args:
        portfolio_returns: Portfolio returns
        market_returns: Market returns
        risk_free_rate: Risk-free rate
        annualization: Annualization factor
        
    Returns:
        Alpha
    """
    if len(portfolio_returns) == 0 or len(market_returns) == 0:
        return 0.0
    
    beta = calculate_beta(portfolio_returns, market_returns)
    
    # Align indices
    common_idx = portfolio_returns.index.intersection(market_returns.index)
    if len(common_idx) == 0:
        return 0.0
    
    portfolio_aligned = portfolio_returns.loc[common_idx]
    market_aligned = market_returns.loc[common_idx]
    
    excess_portfolio = portfolio_aligned - risk_free_rate / annualization
    excess_market = market_aligned - risk_free_rate / annualization
    
    alpha = (excess_portfolio.mean() - beta * excess_market.mean()) * annualization
    
    return alpha


def create_lagged_features(data: pd.DataFrame, columns: List[str],
                          lags: List[int]) -> pd.DataFrame:
    """
    Create lagged features
    
    Args:
        data: Input dataframe
        columns: Columns to create lags for
        lags: List of lag values
        
    Returns:
        Dataframe with lagged features
    """
    df_lagged = data.copy()
    
    for col in columns:
        for lag in lags:
            df_lagged[f"{col}_lag_{lag}"] = data[col].shift(lag)
    
    return df_lagged


def create_rolling_features(data: pd.DataFrame, columns: List[str],
                           windows: List[int], functions: List[str]) -> pd.DataFrame:
    """
    Create rolling window features
    
    Args:
        data: Input dataframe
        columns: Columns to create rolling features for
        windows: List of window sizes
        functions: List of functions to apply ('mean', 'std', 'min', 'max')
        
    Returns:
        Dataframe with rolling features
    """
    df_rolling = data.copy()
    
    for col in columns:
        for window in windows:
            for func in functions:
                if func == 'mean':
                    df_rolling[f"{col}_rolling_mean_{window}"] = (
                        data[col].rolling(window=window).mean()
                    )
                elif func == 'std':
                    df_rolling[f"{col}_rolling_std_{window}"] = (
                        data[col].rolling(window=window).std()
                    )
                elif func == 'min':
                    df_rolling[f"{col}_rolling_min_{window}"] = (
                        data[col].rolling(window=window).min()
                    )
                elif func == 'max':
                    df_rolling[f"{col}_rolling_max_{window}"] = (
                        data[col].rolling(window=window).max()
                    )
    
    return df_rolling


def calculate_technical_indicators(data: pd.DataFrame, price_col: str = 'close') -> pd.DataFrame:
    """
    Calculate technical indicators
    
    Args:
        data: Price data
        price_col: Name of price column
        
    Returns:
        Dataframe with technical indicators
    """
    df = data.copy()
    
    # Simple Moving Averages
    df['sma_20'] = df[price_col].rolling(window=20).mean()
    df['sma_50'] = df[price_col].rolling(window=50).mean()
    df['sma_200'] = df[price_col].rolling(window=200).mean()
    
    # Exponential Moving Averages
    df['ema_12'] = df[price_col].ewm(span=12, adjust=False).mean()
    df['ema_26'] = df[price_col].ewm(span=26, adjust=False).mean()
    
    # MACD
    df['macd'] = df['ema_12'] - df['ema_26']
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_histogram'] = df['macd'] - df['macd_signal']
    
    # RSI
    delta = df[price_col].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    df['bb_middle'] = df[price_col].rolling(window=20).mean()
    bb_std = df[price_col].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
    df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
    df['bb_width'] = df['bb_upper'] - df['bb_lower']
    
    # Average True Range (ATR)
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df[price_col].shift())
    low_close = np.abs(df['low'] - df[price_col].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df['atr'] = true_range.rolling(window=14).mean()
    
    # On-Balance Volume (OBV)
    df['obv'] = 0
    mask = df[price_col] > df[price_col].shift(1)
    df.loc[mask, 'obv'] = df['volume']
    mask = df[price_col] < df[price_col].shift(1)
    df.loc[mask, 'obv'] = -df['volume']
    df['obv'] = df['obv'].cumsum()
    
    # Stochastic Oscillator
    low_14 = df['low'].rolling(window=14).min()
    high_14 = df['high'].rolling(window=14).max()
    df['stoch_k'] = 100 * ((df[price_col] - low_14) / (high_14 - low_14))
    df['stoch_d'] = df['stoch_k'].rolling(window=3).mean()
    
    return df


def check_stationarity(series: pd.Series, alpha: float = 0.05) -> Tuple[bool, float]:
    """
    Check if a time series is stationary using ADF test
    
    Args:
        series: Time series to test
        alpha: Significance level
        
    Returns:
        Tuple of (is_stationary, p_value)
    """
    from statsmodels.tsa.stattools import adfuller
    
    result = adfuller(series.dropna())
    p_value = result[1]
    is_stationary = p_value < alpha
    
    return is_stationary, p_value


def make_stationary(series: pd.Series, method: str = 'diff') -> pd.Series:
    """
    Make a time series stationary
    
    Args:
        series: Input time series
        method: Method to use ('diff', 'log_diff', 'percent_change')
        
    Returns:
        Stationary series
    """
    if method == 'diff':
        return series.diff().dropna()
    elif method == 'log_diff':
        return np.log(series).diff().dropna()
    elif method == 'percent_change':
        return series.pct_change().dropna()
    else:
        raise ValueError(f"Unknown method: {method}")


def split_time_series(data: pd.DataFrame, test_size: float = 0.2,
                     validation_size: float = 0.1) -> Tuple:
    """
    Split time series data into train, validation, and test sets
    
    Args:
        data: Input dataframe
        test_size: Proportion of data for testing
        validation_size: Proportion of data for validation
        
    Returns:
        Tuple of (train, validation, test) dataframes
    """
    n = len(data)
    test_end = n
    test_start = int(n * (1 - test_size))
    val_end = test_start
    val_start = int(val_end * (1 - validation_size))
    
    train_data = data.iloc[:val_start]
    val_data = data.iloc[val_start:val_end]
    test_data = data.iloc[test_start:test_end]
    
    return train_data, val_data, test_data


def calculate_feature_importance(model, feature_names: List[str]) -> pd.DataFrame:
    """
    Calculate feature importance
    
    Args:
        model: Trained model
        feature_names: List of feature names
        
    Returns:
        Dataframe with feature importances
    """
    try:
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            return pd.DataFrame({'feature': feature_names, 'importance': [0] * len(feature_names)})
        
        # Handle multi-output models
        if len(importances.shape) > 1:
            importances = importances.mean(axis=0)
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df
        
    except Exception as e:
        logger = setup_logging(__name__)
        logger.error(f"Error calculating feature importance: {str(e)}")
        return pd.DataFrame({'feature': feature_names, 'importance': [0] * len(feature_names)})


def save_results(results: Dict[str, Any], filename: str = 'results.json'):
    """
    Save results to JSON file
    
    Args:
        results: Results dictionary
        filename: Output filename
    """
    try:
        from config import Config
        config = Config()
        results_path = config.ARTIFACTS_PATH / filename
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger = setup_logging(__name__)
        logger.info(f"Results saved to {results_path}")
        
    except Exception as e:
        logger = setup_logging(__name__)
        logger.error(f"Error saving results: {str(e)}")


def load_results(filename: str = 'results.json') -> Dict[str, Any]:
    """
    Load results from JSON file
    
    Args:
        filename: Input filename
        
    Returns:
        Results dictionary
    """
    try:
        from config import Config
        config = Config()
        results_path = config.ARTIFACTS_PATH / filename
        
        with open(results_path, 'r') as f:
            results = json.load(f)
        
        return results
        
    except Exception as e:
        logger = setup_logging(__name__)
        logger.error(f"Error loading results: {str(e)}")
        return {}


def get_data_hash(data: pd.DataFrame) -> str:
    """
    Calculate hash of dataframe for caching
    
    Args:
        data: Input dataframe
        
    Returns:
        Hash string
    """
    # Convert to bytes and hash
    data_bytes = pd.util.hash_pandas_object(data).values.tobytes()
    return hashlib.md5(data_bytes).hexdigest()
