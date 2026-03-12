"""
Feature engineering for trading models
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import ta
import structlog

from config import config
from utils import save_pickle, load_pickle

logger = structlog.get_logger(__name__)

class FeatureEngineer:
    """Feature engineering for trading data"""
    
    def __init__(self):
        self.scalers: Dict[str, StandardScaler] = {}
        self.feature_selector = None
        self.selected_features: List[str] = []
        
    def create_lag_features(self, df: pd.DataFrame, columns: List[str], lags: List[int]) -> pd.DataFrame:
        """Create lag features for specified columns"""
        try:
            logger.info("Creating lag features", columns=columns, lags=lags)
            
            for column in columns:
                for lag in lags:
                    df[f'{column}_lag_{lag}'] = df[column].shift(lag)
            
            return df
            
        except Exception as e:
            logger.error("Failed to create lag features", error=str(e))
            raise
    
    def create_rolling_features(self, df: pd.DataFrame, columns: List[str], windows: List[int]) -> pd.DataFrame:
        """Create rolling window features"""
        try:
            logger.info("Creating rolling features", columns=columns, windows=windows)
            
            for column in columns:
                for window in windows:
                    # Rolling statistics
                    df[f'{column}_roll_mean_{window}'] = df[column].rolling(window=window).mean()
                    df[f'{column}_roll_std_{window}'] = df[column].rolling(window=window).std()
                    df[f'{column}_roll_min_{window}'] = df[column].rolling(window=window).min()
                    df[f'{column}_roll_max_{window}'] = df[column].rolling(window=window).max()
                    df[f'{column}_roll_skew_{window}'] = df[column].rolling(window=window).skew()
                    df[f'{column}_roll_kurt_{window}'] = df[column].rolling(window=window).kurt()
            
            return df
            
        except Exception as e:
            logger.error("Failed to create rolling features", error=str(e))
            raise
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create time-based features"""
        try:
            logger.info("Creating time features")
            
            # Extract time components
            df['hour'] = df.index.hour
            df['day_of_week'] = df.index.dayofweek
            df['day_of_month'] = df.index.day
            df['week_of_year'] = df.index.isocalendar().week
            df['month'] = df.index.month
            df['quarter'] = df.index.quarter
            
            # Cyclical encoding for hour and day of week
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            
            # Market session features
            df['is_london_session'] = ((df['hour'] >= 8) & (df['hour'] < 17)).astype(int)
            df['is_ny_session'] = ((df['hour'] >= 13) & (df['hour'] < 22)).astype(int)
            df['is_asian_session'] = ((df['hour'] >= 0) & (df['hour'] < 9)).astype(int)
            
            return df
            
        except Exception as e:
            logger.error("Failed to create time features", error=str(e))
            raise
    
    def create_ta_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create technical analysis features using ta library"""
        try:
            logger.info("Creating TA features")
            
            # Add all ta features
            df = ta.add_all_ta_features(
                df,
                open="open",
                high="high",
                low="low",
                close="close",
                volume="volume",
                fillna=True
            )
            
            # Custom features
            df['atr'] = ta.volatility.average_true_range(
                df['high'], df['low'], df['close'], window=14
            )
            
            df['adx'] = ta.trend.adx(
                df['high'], df['low'], df['close'], window=14
            )
            
            df['obv'] = ta.volume.on_balance_volume(df['close'], df['volume'])
            
            # Remove columns with too many NaN values
            threshold = 0.3 * len(df)
            df = df.dropna(thresh=threshold, axis=1)
            
            logger.info("TA features created", feature_count=len(df.columns))
            
            return df
            
        except Exception as e:
            logger.error("Failed to create TA features", error=str(e))
            raise
    
    def create_target_variable(self, df: pd.DataFrame, horizon: int = 10) -> pd.DataFrame:
        """Create target variable for prediction"""
        try:
            logger.info("Creating target variable", horizon=horizon)
            
            # Binary classification: Will price go up in next N periods?
            df['target'] = (df['close'].shift(-horizon) > df['close']).astype(int)
            
            # Multi-class classification
            future_returns = df['close'].pct_change(horizon).shift(-horizon)
            df['target_class'] = pd.qcut(future_returns, q=3, labels=[0, 1, 2])
            
            # Regression target: Future returns
            df['target_regression'] = future_returns
            
            return df
            
        except Exception as e:
            logger.error("Failed to create target variable", error=str(e))
            raise
    
    def create_sequence_features(self, df: pd.DataFrame, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for time series models"""
        try:
            logger.info("Creating sequence features", sequence_length=sequence_length)
            
            # Prepare data
            features = df.drop(columns=['target', 'target_class', 'target_regression'], errors='ignore')
            target = df['target'].values if 'target' in df.columns else None
            
            # Create sequences
            X_sequences = []
            y_sequences = []
            
            for i in range(len(features) - sequence_length):
                X_sequences.append(features.iloc[i:i+sequence_length].values)
                if target is not None:
                    y_sequences.append(target[i+sequence_length])
            
            X = np.array(X_sequences)
            y = np.array(y_sequences) if target is not None else None
            
            logger.info("Sequence features created", 
                       sequences=len(X_sequences),
                       shape=X.shape)
            
            return X, y
            
        except Exception as e:
            logger.error("Failed to create sequence features", error=str(e))
            raise
    
    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale features using StandardScaler"""
        try:
            logger.info("Scaling features", fit=fit)
            
            # Select numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            
            if fit:
                # Fit new scalers
                for col in numeric_cols:
                    scaler = StandardScaler()
                    df[col] = scaler.fit_transform(df[[col]])
                    self.scalers[col] = scaler
            else:
                # Transform using existing scalers
                for col in numeric_cols:
                    if col in self.scalers:
                        df[col] = self.scalers[col].transform(df[[col]])
                    else:
                        logger.warning(f"No scaler found for column {col}, using default")
                        scaler = StandardScaler()
                        df[col] = scaler.fit_transform(df[[col]])
                        self.scalers[col] = scaler
            
            return df
            
        except Exception as e:
            logger.error("Failed to scale features", error=str(e))
            raise
    
    def select_features(
        self, 
        X: pd.DataFrame, 
        y: pd.Series, 
        k: int = 50,
        method: str = 'mutual_info'
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Select top k features using statistical tests"""
        try:
            logger.info("Selecting features", k=k, method=method)
            
            # Choose selector based on method
            if method == 'mutual_info':
                selector = SelectKBest(score_func=mutual_info_classif, k=k)
            else:
                selector = SelectKBest(score_func=f_classif, k=k)
            
            # Fit selector
            X_selected = selector.fit_transform(X, y)
            
            # Get selected feature names
            selected_indices = selector.get_support(indices=True)
            self.selected_features = X.columns[selected_indices].tolist()
            self.feature_selector = selector
            
            logger.info("Features selected", 
                       selected_count=len(self.selected_features),
                       total_features=len(X.columns))
            
            return X.iloc[:, selected_indices], self.selected_features
            
        except Exception as e:
            logger.error("Failed to select features", error=str(e))
            raise
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'ffill') -> pd.DataFrame:
        """Handle missing values in the dataframe"""
        try:
            logger.info("Handling missing values", strategy=strategy)
            
            if strategy == 'ffill':
                df = df.fillna(method='ffill')
            elif strategy == 'bfill':
                df = df.fillna(method='bfill')
            elif strategy == 'mean':
                df = df.fillna(df.mean())
            elif strategy == 'median':
                df = df.fillna(df.median())
            elif strategy == 'drop':
                df = df.dropna()
            else:
                df = df.fillna(method='ffill')
            
            # Drop any remaining NaN values
            df = df.dropna()
            
            logger.info("Missing values handled", 
                       remaining_nulls=df.isnull().sum().sum(),
                       rows=len(df))
            
            return df
            
        except Exception as e:
            logger.error("Failed to handle missing values", error=str(e))
            raise
    
    def split_train_test(
        self, 
        df: pd.DataFrame, 
        test_size: float = 0.2,
        time_based: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into train and test sets"""
        try:
            logger.info("Splitting data", test_size=test_size, time_based=time_based)
            
            if time_based:
                # Time-based split
                split_idx = int(len(df) * (1 - test_size))
                train_df = df.iloc[:split_idx]
                test_df = df.iloc[split_idx:]
            else:
                # Random split
                from sklearn.model_selection import train_test_split
                train_df, test_df = train_test_split(df, test_size=test_size, shuffle=False)
            
            logger.info("Data split completed", 
                       train_rows=len(train_df),
                       test_rows=len(test_df))
            
            return train_df, test_df
            
        except Exception as e:
            logger.error("Failed to split data", error=str(e))
            raise
    
    def save_feature_pipeline(self, filepath: str):
        """Save feature engineering pipeline"""
        try:
            pipeline_data = {
                'scalers': self.scalers,
                'feature_selector': self.feature_selector,
                'selected_features': self.selected_features
            }
            
            save_pickle(pipeline_data, filepath)
            logger.info("Feature pipeline saved", filepath=filepath)
            
        except Exception as e:
            logger.error("Failed to save feature pipeline", error=str(e))
            raise
    
    def load_feature_pipeline(self, filepath: str):
        """Load feature engineering pipeline"""
        try:
            pipeline_data = load_pickle(filepath)
            
            self.scalers = pipeline_data['scalers']
            self.feature_selector = pipeline_data['feature_selector']
            self.selected_features = pipeline_data['selected_features']
            
            logger.info("Feature pipeline loaded", filepath=filepath)
            
        except Exception as e:
            logger.error("Failed to load feature pipeline", error=str(e))
            raise
