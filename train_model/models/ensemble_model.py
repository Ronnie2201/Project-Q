"""
Ensemble model implementation combining multiple models.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Union, Callable
import warnings
import pickle
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from .base_model import BaseModel


class EnsembleModel(BaseModel, BaseEstimator, RegressorMixin):
    """
    Ensemble model that combines predictions from multiple base models.
    
    Supports various ensemble methods: averaging, weighted averaging,
    stacking, and voting.
    """
    
    def __init__(self, base_models: List[BaseModel],
                 ensemble_method: str = 'average',
                 weights: Optional[List[float]] = None,
                 meta_model: Optional[BaseModel] = None,
                 use_probas: bool = False, **kwargs):
        """
        Initialize ensemble model.
        
        Args:
            base_models: List of base models to ensemble
            ensemble_method: Ensemble method ('average', 'weighted', 'stacking', 'voting')
            weights: Weights for weighted averaging (must sum to 1)
            meta_model: Meta model for stacking
            use_probas: Whether to use probabilities (for classification)
        """
        super().__init__(**kwargs)
        
        self.base_models = base_models
        self.ensemble_method = ensemble_method
        self.weights = weights
        self.meta_model = meta_model
        self.use_probas = use_probas
        
        # Validate ensemble method
        valid_methods = ['average', 'weighted', 'stacking', 'voting']
        if ensemble_method not in valid_methods:
            raise ValueError(f"ensemble_method must be one of {valid_methods}")
        
        # Validate weights if weighted method is used
        if ensemble_method == 'weighted':
            if weights is None:
                raise ValueError("Weights must be provided for weighted ensemble")
            if len(weights) != len(base_models):
                raise ValueError("Number of weights must match number of base models")
            if not np.isclose(sum(weights), 1.0):
                warnings.warn("Weights do not sum to 1.0, normalizing...")
                self.weights = [w / sum(weights) for w in weights]
        
        # Validate meta model for stacking
        if ensemble_method == 'stacking' and meta_model is None:
            raise ValueError("meta_model must be provided for stacking")
        
        # Track if models are fitted
        self.fitted_ = False
        self.n_base_models_ = len(base_models)
        
    def fit(self, X: np.ndarray, y: np.ndarray,
            sample_weight: Optional[np.ndarray] = None,
            **kwargs) -> 'EnsembleModel':
        """
        Fit the ensemble model.
        
        Args:
            X: Training features
            y: Training targets
            sample_weight: Sample weights
            **kwargs: Additional parameters
            
        Returns:
            self: Fitted ensemble model
        """
        # Fit all base models
        for i, model in enumerate(self.base_models):
            if hasattr(model, 'fit'):
                print(f"Training base model {i+1}/{self.n_base_models_}...")
                
                # Check if model supports sample_weight
                fit_params = {}
                if sample_weight is not None and hasattr(model, 'sample_weight'):
                    fit_params['sample_weight'] = sample_weight
                
                # Fit model with additional kwargs
                fit_params.update(kwargs)
                model.fit(X, y, **fit_params)
            else:
                warnings.warn(f"Model {i+1} does not have a fit method, skipping")
        
        # For stacking, fit meta model on base model predictions
        if self.ensemble_method == 'stacking' and self.meta_model is not None:
            print("Training meta model for stacking...")
            
            # Get base model predictions
            base_predictions = self._get_base_predictions(X)
            
            # Fit meta model
            if hasattr(self.meta_model, 'fit'):
                self.meta_model.fit(base_predictions, y, **kwargs)
            else:
                warnings.warn("Meta model does not have a fit method")
        
        self.fitted_ = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the ensemble model.
        
        Args:
            X: Input features array
            
        Returns:
            Ensemble predictions array
        """
        check_is_fitted(self, 'fitted_')
        
        if self.ensemble_method == 'average':
            return self._predict_average(X)
        elif self.ensemble_method == 'weighted':
            return self._predict_weighted(X)
        elif self.ensemble_method == 'stacking':
            return self._predict_stacking(X)
        elif self.ensemble_method == 'voting':
            return self._predict_voting(X)
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
    
    def _predict_average(self, X: np.ndarray) -> np.ndarray:
        """
        Average predictions from base models.
        
        Args:
            X: Input features
            
        Returns:
            Averaged predictions
        """
        predictions = []
        for model in self.base_models:
            pred = model.predict(X)
            predictions.append(pred)
        
        return np.mean(predictions, axis=0)
    
    def _predict_weighted(self, X: np.ndarray) -> np.ndarray:
        """
        Weighted average predictions from base models.
        
        Args:
            X: Input features
            
        Returns:
            Weighted averaged predictions
        """
        weighted_sum = None
        for i, model in enumerate(self.base_models):
            pred = model.predict(X)
            
            if weighted_sum is None:
                weighted_sum = self.weights[i] * pred
            else:
                weighted_sum += self.weights[i] * pred
        
        return weighted_sum
    
    def _predict_stacking(self, X: np.ndarray) -> np.ndarray:
        """
        Stacking predictions using meta model.
        
        Args:
            X: Input features
            
        Returns:
            Stacked predictions
        """
        base_predictions = self._get_base_predictions(X)
        return self.meta_model.predict(base_predictions)
    
    def _predict_voting(self, X: np.ndarray) -> np.ndarray:
        """
        Voting predictions (for classification).
        
        Args:
            X: Input features
            
        Returns:
            Voting predictions
        """
        predictions = []
        for model in self.base_models:
            if self.use_probas and hasattr(model, 'predict_proba'):
                pred = model.predict_proba(X)
            else:
                pred = model.predict(X)
            predictions.append(pred)
        
        # For classification, use majority vote
        if self.use_probas:
            # Average probabilities
            avg_probas = np.mean(predictions, axis=0)
            return np.argmax(avg_probas, axis=1)
        else:
            # Majority vote
            predictions = np.array(predictions)
            from scipy import stats
            return stats.mode(predictions, axis=0)[0].flatten()
    
    def _get_base_predictions(self, X: np.ndarray) -> np.ndarray:
        """
        Get predictions from all base models.
        
        Args:
            X: Input features
            
        Returns:
            Concatenated predictions from all base models
        """
        base_preds = []
        for model in self.base_models:
            if self.use_probas and hasattr(model, 'predict_proba'):
                pred = model.predict_proba(X)
            else:
                pred = model.predict(X)
            
            # Reshape if needed
            if pred.ndim == 1:
                pred = pred.reshape(-1, 1)
            
            base_preds.append(pred)
        
        return np.hstack(base_preds)
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray = None, y_val: np.ndarray = None,
                   **kwargs) -> Dict[str, Any]:
        """
        Train the ensemble model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            **kwargs: Additional training parameters
            
        Returns:
            Training history dictionary
        """
        # Fit ensemble
        self.fit(X_train, y_train, **kwargs)
        
        # Get predictions
        train_pred = self.predict(X_train)
        val_pred = self.predict(X_val) if X_val is not None else None
        
        return {
            'model': self,
            'train_predictions': train_pred,
            'val_predictions': val_pred,
            'ensemble_method': self.ensemble_method,
            'base_models': [type(model).__name__ for model in self.base_models]
        }
    
    def get_base_model_predictions(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Get individual predictions from each base model.
        
        Args:
            X: Input features
            
        Returns:
            Dictionary of model names to predictions
        """
        predictions = {}
        for i, model in enumerate(self.base_models):
            model_name = f"model_{i+1}_{type(model).__name__}"
            predictions[model_name] = model.predict(X)
        
        return predictions
    
    def save(self, path: str):
        """
        Save ensemble model to file.
        
        Args:
            path: Path to save the model
        """
        # Save using pickle
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: str, **kwargs):
        """
        Load ensemble model from file.
        
        Args:
            path: Path to the saved model
            **kwargs: Additional parameters
            
        Returns:
            Loaded ensemble model instance
        """
        with open(path, 'rb') as f:
            model = pickle.load(f)
        
        return model
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get ensemble model configuration.
        
        Returns:
            Model configuration dictionary
        """
        return {
            'model_type': 'Ensemble',
            'ensemble_method': self.ensemble_method,
            'n_base_models': self.n_base_models_,
            'base_model_types': [type(model).__name__ for model in self.base_models],
            'weights': self.weights,
            'meta_model_type': type(self.meta_model).__name__ if self.meta_model else None,
            'use_probas': self.use_probas
        }
