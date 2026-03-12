"""
XGBoost model implementation for time series forecasting.
"""

import xgboost as xgb
import numpy as np
from typing import Dict, Any, Optional, Tuple, Union
import warnings
import json
import pickle

from .base_model import BaseModel


class XGBoostModel(BaseModel):
    """
    XGBoost model for time series forecasting.
    
    This model implements XGBoost with time series specific features
    and custom objective functions.
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 6,
                 learning_rate: float = 0.1, objective: str = 'reg:squarederror',
                 subsample: float = 0.8, colsample_bytree: float = 0.8,
                 random_state: int = 42, n_jobs: int = -1, **kwargs):
        """
        Initialize XGBoost model.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Boosting learning rate
            objective: Objective function
            subsample: Subsample ratio of training instances
            colsample_bytree: Subsample ratio of columns
            random_state: Random seed
            n_jobs: Number of parallel threads
        """
        super().__init__(**kwargs)
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.objective = objective
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        # Initialize model
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            objective=objective,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=n_jobs,
            enable_categorical=False
        )
        
        # Feature importances
        self.feature_importances_ = None
        
    def fit(self, X: np.ndarray, y: np.ndarray,
            eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            verbose: bool = False, **kwargs) -> 'XGBoostModel':
        """
        Fit the XGBoost model.
        
        Args:
            X: Training features
            y: Training targets
            eval_set: Validation set for early stopping
            verbose: Whether to print training progress
            **kwargs: Additional parameters for fit
            
        Returns:
            self: Fitted model
        """
        # Prepare eval_set for xgboost
        eval_set_xgb = None
        if eval_set is not None:
            eval_set_xgb = [(eval_set[0], eval_set[1])]
        
        # Fit model
        self.model.fit(
            X, y,
            eval_set=eval_set_xgb,
            verbose=verbose,
            **kwargs
        )
        
        # Store feature importances
        self.feature_importances_ = self.model.feature_importances_
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the model.
        
        Args:
            X: Input features array
            
        Returns:
            Predictions array
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (for classification tasks).
        
        Args:
            X: Input features array
            
        Returns:
            Probability array
        """
        if self.objective.startswith('binary:'):
            return self.model.predict_proba(X)
        else:
            raise ValueError("predict_proba is only available for classification")
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray = None, y_val: np.ndarray = None,
                   early_stopping_rounds: int = 10, **kwargs) -> Dict[str, Any]:
        """
        Train the XGBoost model with validation.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            early_stopping_rounds: Early stopping rounds
            **kwargs: Additional training parameters
            
        Returns:
            Training history dictionary
        """
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = (X_val, y_val)
        
        # Fit model
        self.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            verbose=False
        )
        
        # Get training history
        evals_result = self.model.evals_result() if hasattr(self.model, 'evals_result') else {}
        
        # Make predictions
        train_pred = self.predict(X_train)
        val_pred = self.predict(X_val) if X_val is not None else None
        
        return {
            'model': self,
            'training_loss': evals_result.get('validation_0', {}).get('rmse', []),
            'validation_loss': evals_result.get('validation_1', {}).get('rmse', []),
            'feature_importances': self.feature_importances_,
            'train_predictions': train_pred,
            'val_predictions': val_pred
        }
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importances.
        
        Returns:
            Array of feature importances
        """
        if self.feature_importances_ is None:
            warnings.warn("Model has not been fitted yet. Feature importances not available.")
            return np.array([])
        
        return self.feature_importances_
    
    def save(self, path: str):
        """
        Save model to file.
        
        Args:
            path: Path to save the model
        """
        # Save model using pickle
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        
        # Also save config as JSON
        config_path = path.replace('.pkl', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(self.get_config(), f, indent=2)
    
    @classmethod
    def load(cls, path: str, **kwargs):
        """
        Load model from file.
        
        Args:
            path: Path to the saved model
            **kwargs: Additional parameters
            
        Returns:
            Loaded model instance
        """
        with open(path, 'rb') as f:
            model = pickle.load(f)
        
        return model
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get model configuration.
        
        Returns:
            Model configuration dictionary
        """
        return {
            'model_type': 'XGBoost',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'objective': self.objective,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs
        }
