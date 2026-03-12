"""
Base Model Module
Abstract base class for all trading models
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from pathlib import Path
import pickle

from config import Config


class BaseModel(ABC):
    """Abstract base class for trading models"""
    
    def __init__(self, config: Config = None, **kwargs):
        """
        Initialize base model
        
        Args:
            config: Configuration object
            **kwargs: Model-specific parameters
        """
        self.config = config or Config()
        self.model = None
        self.feature_names = []
        self.training_history = {}
        self.params = kwargs
        
        # Model metadata
        self.version = "1.0.0"
        self.created_at = pd.Timestamp.now()
        
    @abstractmethod
    def build_model(self):
        """Build the model architecture"""
        pass
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series,
           X_val: Optional[pd.DataFrame] = None,
           y_val: Optional[pd.Series] = None):
        """
        Train the model
        
        Args:
            X: Training features
            y: Training target
            X_val: Validation features
            y_val: Validation target
        """
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        pass
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X: Test features
            y: Test target
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(X)
        
        # Default evaluation metrics
        from sklearn.metrics import (
            mean_squared_error, mean_absolute_error, r2_score
        )
        
        metrics = {
            'mse': mean_squared_error(y, predictions),
            'mae': mean_absolute_error(y, predictions),
            'r2': r2_score(y, predictions)
        }
        
        return metrics
    
    def save(self, path: Path):
        """
        Save model to disk
        
        Args:
            path: Path to save model
        """
        try:
            with open(path, 'wb') as f:
                pickle.dump(self, f)
        except Exception as e:
            logging.error(f"Error saving model: {str(e)}")
            raise
    
    @classmethod
    def load(cls, path: Path) -> 'BaseModel':
        """
        Load model from disk
        
        Args:
            path: Path to saved model
            
        Returns:
            Loaded model
        """
        try:
            with open(path, 'rb') as f:
                model = pickle.load(f)
            return model
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise
    
    def get_params(self) -> Dict[str, Any]:
        """
        Get model parameters
        
        Returns:
            Dictionary of parameters
        """
        return self.params.copy()
    
    def set_params(self, **params):
        """
        Set model parameters
        
        Args:
            **params: Parameters to set
        """
        self.params.update(params)
        if self.model is not None:
            self.build_model()
    
    def get_training_history(self) -> Dict[str, Any]:
        """
        Get training history
        
        Returns:
            Training history
        """
        return self.training_history.copy()
    
    def feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Calculate feature importance
        
        Returns:
            DataFrame with feature importances or None if not available
        """
        return None
    
    def predict_proba(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Predict probabilities (for classification models)
        
        Args:
            X: Input features
            
        Returns:
            Probability predictions or None if not applicable
        """
        return None
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information
        
        Returns:
            Dictionary with model info
        """
        return {
            'model_type': self.__class__.__name__,
            'version': self.version,
            'created_at': self.created_at,
            'feature_names': self.feature_names,
            'parameters': self.params,
            'has_feature_importance': self.feature_importance() is not None,
            'has_probability': self.predict_proba is not None
        }
    
    def validate_features(self, X: pd.DataFrame) -> bool:
        """
        Validate input features
        
        Args:
            X: Input features
            
        Returns:
            True if features are valid
        """
        if not self.feature_names:
            return True
        
        expected_features = set(self.feature_names)
        actual_features = set(X.columns)
        
        return expected_features.issubset(actual_features)
