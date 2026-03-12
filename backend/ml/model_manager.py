
"""
Machine Learning model manager
"""

import asyncio
import pickle
import json
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from loguru import logger
import hashlib
import gc

# ML Libraries
try:
    import xgboost as xgb
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:
    xgb = None
    XGBClassifier = None
    XGBRegressor = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None

try:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
except ImportError:
    pass

try:
    import tensorflow as tf
except ImportError:
    tf = None

from config import settings
from models.model_registry import ModelRegistry
from models import get_db_session

class BaseModel:
    """Base model class"""
    
    def __init__(self, name: str, version: str, model_type: str, algorithm: str):
        self.name = name
        self.version = version
        self.model_type = model_type
        self.algorithm = algorithm
        self.model = None
        self.scaler = None
        self.features = []
        self.hyperparameters = {}
        self.metrics = {}
        self.last_trained = None
        self.is_loaded = False
    
    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """Make prediction"""
        raise NotImplementedError
    
    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Predict probabilities"""
        raise NotImplementedError
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs):
        """Train model"""
        raise NotImplementedError
    
    def save(self, file_path: str):
        """Save model to file"""
        raise NotImplementedError
    
    def load(self, file_path: str):
        """Load model from file"""
        raise NotImplementedError
    
    def get_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "name": self.name,
            "version": self.version,
            "model_type": self.model_type,
            "algorithm": self.algorithm,
            "features": self.features,
            "hyperparameters": self.hyperparameters,
            "metrics": self.metrics,
            "last_trained": self.last_trained,
            "is_loaded": self.is_loaded,
        }

class XGBoostModel(BaseModel):
    """XGBoost model implementation"""
    
    def __init__(self, name: str, version: str, model_type: str = "classification"):
        super().__init__(name, version, model_type, "xgboost")
        
        if model_type == "classification":
            self.model = XGBClassifier()
        else:
            self.model = XGBRegressor()
    
    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None:
            raise ValueError("Model not loaded")
        
        if self.scaler:
            features = self.scaler.transform(features)
        
        if self.model_type == "classification":
            prediction = self.model.predict(features)[0]
            proba = self.model.predict_proba(features)[0]
            confidence = max(proba)
            
            return {
                "prediction": int(prediction),
                "confidence": float(confidence),
                "probabilities": proba.tolist(),
                "signal": "buy" if prediction == 1 else "sell",
            }
        else:
            prediction = self.model.predict(features)[0]
            return {
                "prediction": float(prediction),
                "confidence": 0.5,  # Regression doesn't have confidence scores
            }
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs):
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y, **kwargs)
        
        # Calculate metrics
        if self.model_type == "classification":
            y_pred = self.model.predict(X_scaled)
            self.metrics = {
                "accuracy": accuracy_score(y, y_pred),
                "precision": precision_score(y, y_pred, average="weighted"),
                "recall": recall_score(y, y_pred, average="weighted"),
                "f1_score": f1_score(y, y_pred, average="weighted"),
            }
        
        self.last_trained = datetime.utcnow()
        self.is_loaded = True
    
    def save(self, file_path: str):
        """Save model to file"""
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "features": self.features,
            "hyperparameters": self.hyperparameters,
            "metrics": self.metrics,
            "last_trained": self.last_trained,
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, file_path: str):
        """Load model from file"""
        with open(file_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.features = model_data["features"]
        self.hyperparameters = model_data.get("hyperparameters", {})
        self.metrics = model_data.get("metrics", {})
        self.last_trained = model_data.get("last_trained")
        self.is_loaded = True

class LSTMModel(BaseModel):
    """LSTM model for time series prediction"""
    
    def __init__(self, name: str, version: str, input_shape: Tuple[int, int]):
        super().__init__(name, version, "regression", "lstm")
        self.input_shape = input_shape
        self.sequence_length = input_shape[0]
        self.feature_count = input_shape[1]
        
        if torch:
            self.model = self._build_model()
    
    def _build_model(self):
        """Build LSTM model architecture"""
        model = nn.Sequential(
            nn.LSTM(
                input_size=self.feature_count,
                hidden_size=50,
                num_layers=2,
                batch_first=True,
                dropout=0.2,
            ),
            nn.Linear(50, 25),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(25, 1),
        )
        return model
    
    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None:
            raise ValueError("Model not loaded")
        
        if torch is None:
            raise ImportError("PyTorch is not installed")
        
        # Prepare input
        features_tensor = torch.FloatTensor(features).unsqueeze(0)
        
        # Make prediction
        with torch.no_grad():
            prediction = self.model(features_tensor)
        
        return {
            "prediction": float(prediction.item()),
            "confidence": 0.5,
        }
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs):
        if torch is None:
            raise ImportError("PyTorch is not installed")
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).unsqueeze(1)
        
        # Create dataset and dataloader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        # Training loop
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        epochs = kwargs.get("epochs", 100)
        
        for epoch in range(epochs):
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                predictions = self.model(batch_X)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
        
        self.last_trained = datetime.utcnow()
        self.is_loaded = True
    
    def save(self, file_path: str):
        """Save model to file"""
        if torch is None:
            raise ImportError("PyTorch is not installed")
        
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "features": self.features,
            "hyperparameters": self.hyperparameters,
            "metrics": self.metrics,
            "last_trained": self.last_trained,
            "input_shape": self.input_shape,
        }, file_path)
    
    def load(self, file_path: str):
        """Load model from file"""
        if torch is None:
            raise ImportError("PyTorch is not installed")
        
        checkpoint = torch.load(file_path)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.features = checkpoint["features"]
        self.hyperparameters = checkpoint.get("hyperparameters", {})
        self.metrics = checkpoint.get("metrics", {})
        self.last_trained = checkpoint.get("last_trained")
        self.input_shape = checkpoint.get("input_shape", (10, 5))
        self.is_loaded = True

class RandomForestModel(BaseModel):
    """Random Forest model implementation"""
    
    def __init__(self, name: str, version: str, model_type: str = "classification"):
        super().__init__(name, version, model_type, "random_forest")
        
        if model_type == "classification":
            self.model = RandomForestClassifier()
        else:
            self.model = RandomForestRegressor()
    
    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        if not self.is_loaded or self.model is None:
            raise ValueError("Model not loaded")
        
        if self.model_type == "classification":
            prediction = self.model.predict(features)[0]
            proba = self.model.predict_proba(features)[0]
            confidence = max(proba)
            
            return {
                "prediction": int(prediction),
                "confidence": float(confidence),
                "probabilities": proba.tolist(),
                "signal": "buy" if prediction == 1 else "sell",
            }
        else:
            prediction = self.model.predict(features)[0]
            return {
                "prediction": float(prediction),
                "confidence": 0.5,
            }
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs):
        self.model.fit(X, y, **kwargs)
        
        if self.model_type == "classification":
            y_pred = self.model.predict(X)
            self.metrics = {
                "accuracy": accuracy_score(y, y_pred),
                "precision": precision_score(y, y_pred, average="weighted"),
                "recall": recall_score(y, y_pred, average="weighted"),
                "f1_score": f1_score(y, y_pred, average="weighted"),
            }
        
        self.last_trained = datetime.utcnow()
        self.is_loaded = True
    
    def save(self, file_path: str):
        model_data = {
            "model": self.model,
            "features": self.features,
            "hyperparameters": self.hyperparameters,
            "metrics": self.metrics,
            "last_trained": self.last_trained,
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load(self, file_path: str):
        with open(file_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data["model"]
        self.features = model_data["features"]
        self.hyperparameters = model_data.get("hyperparameters", {})
        self.metrics = model_data.get("metrics", {})
        self.last_trained = model_data.get("last_trained")
        self.is_loaded = True

class ModelManager:
    """Manager for all ML models"""
    
    def __init__(self, models_dir: str = None):
        self.models_dir = models_dir or settings.ML_MODELS_DIR
        self.models: Dict[str, BaseModel] = {}
        self.model_registry: Optional[ModelRegistry] = None
        self.is_initialized = False
        
        # Ensure models directory exists
        Path(self.models_dir).mkdir(parents=True, exist_ok=True)
    
    async def initialize(self):
        """Initialize model manager"""
        if not self.is_initialized:
            # Initialize database connection
            async for db_session in get_db_session():
                self.model_registry = ModelRegistry(db_session)
                break
            
            self.is_initialized = True
    
    async def load_all_models(self):
        """Load all models from database and files"""
        if not self.is_initialized:
            await self.initialize()
        
        if not self.model_registry:
            return
        
        # Get all active models from registry
        models = await self.model_registry.get_active_models()
        
        for model_info in models:
            try:
                await self.load_model(model_info.name, model_info.version)
            except Exception as e:
                logger.error(f"Failed to load model {model_info.name}:{model_info.version}: {e}")
    
    async def load_model(self, name: str, version: str = None) -> Optional[BaseModel]:
        """Load a specific model"""
        if not self.model_registry:
            await self.initialize()
        
        # Get model info from registry
        model_info = await self.model_registry.get_model(name, version)
        if not model_info:
            logger.warning(f"Model {name}:{version or 'latest'} not found in registry")
            return None
        
        # Check if already loaded
        model_key = f"{name}:{model_info.version}"
        if model_key in self.models:
            return self.models[model_key]
        
        # Load model from file
        try:
            model = self._create_model_instance(
                name=model_info.name,
                version=model_info.version,
                model_type=model_info.model_type,
                algorithm=model_info.algorithm,
            )
            
            if model:
                model.load(model_info.file_path)
                model.features = model_info.features
                model.hyperparameters = model_info.hyperparameters
                model.metrics = {
                    "accuracy": model_info.accuracy,
                    "precision": model_info.precision,
                    "recall": model_info.recall,
                    "f1_score": model_info.f1_score,
                }
                
                self.models[model_key] = model
                logger.info(f"Loaded model {model_key}")
                return model
        
        except Exception as e:
            logger.error(f"Failed to load model {model_key} from {model_info.file_path}: {e}")
        
        return None
    
    def _create_model_instance(
        self,
        name: str,
        version: str,
        model_type: str,
        algorithm: str,
    ) -> Optional[BaseModel]:
        """Create model instance based on algorithm"""
        algorithm = algorithm.lower()
        
        if algorithm == "xgboost":
            if XGBClassifier is None:
                logger.error("XGBoost is not installed")
                return None
            return XGBoostModel(name, version, model_type)
        
        elif algorithm == "lstm":
            if torch is None:
                logger.error("PyTorch is not installed")
                return None
            # Default input shape, should be configured per model
            return LSTMModel(name, version, input_shape=(10, 5))
        
        elif algorithm == "random_forest":
            return RandomForestModel(name, version, model_type)
        
        elif algorithm == "logistic_regression":
            model = BaseModel(name, version, model_type, algorithm)
            model.model = LogisticRegression()
            return model
        
        elif algorithm == "linear_regression":
            model = BaseModel(name, version, model_type, algorithm)
            model.model = LinearRegression()
            return model
        
        else:
            logger.warning(f"Unknown algorithm: {algorithm}")
            return None
    
    async def predict(
        self,
        model_name: str,
        features: Dict[str, Any],
        symbol: str,
        version: str = None,
    ) -> Dict[str, Any]:
        """Make prediction using a model"""
        # Load model if not already loaded
        model = await self.load_model(model_name, version)
        if not model:
            raise ValueError(f"Model {model_name} not found or not loaded")
        
        # Convert features to numpy array
        feature_values = []
        for feature_name in model.features:
            if feature_name in features:
                feature_values.append(features[feature_name])
            else:
                # Handle missing features
                feature_values.append(0.0)
                logger.warning(f"Missing feature {feature_name}, using 0.0")
        
        X = np.array([feature_values])
        
        # Make prediction
        try:
            prediction = model.predict(X)
            
            # Save prediction to database
            if self.model_registry:
                await self.model_registry.save_prediction(
                    model_id=0,  # Would need actual model ID
                    symbol=symbol,
                    prediction=prediction,
                    features=features,
                )
            
            return prediction
        
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    async def train_model(
        self,
        name: str,
        version: str,
        model_type: str,
        algorithm: str,
        features: List[str],
        X: np.ndarray,
        y: np.ndarray,
        hyperparameters: Optional[Dict[str, Any]] = None,
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """Train a new model"""
        # Create model instance
        model = self._create_model_instance(name, version, model_type, algorithm)
        if not model:
            raise ValueError(f"Failed to create model with algorithm {algorithm}")
        
        model.features = features
        model.hyperparameters = hyperparameters or {}
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Train model
        model.train(X_train, y_train, **model.hyperparameters)
        
        # Calculate test metrics
        if model_type == "classification":
            y_pred = model.model.predict(X_test)
            test_metrics = {
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, average="weighted"),
                "recall": recall_score(y_test, y_pred, average="weighted"),
                "f1_score": f1_score(y_test, y_pred, average="weighted"),
            }
        else:
            y_pred = model.model.predict(X_test)
            mse = np.mean((y_test - y_pred) ** 2)
            test_metrics = {
                "mse": float(mse),
                "rmse": float(np.sqrt(mse)),
            }
        
        # Combine metrics
        all_metrics = {**model.metrics, **{"test_" + k: v for k, v in test_metrics.items()}}
        
        # Save model to file
        file_path = await self.model_registry.get_model_file_path(name, version)
        model.save(file_path)
        
        # Register model in database
        if self.model_registry:
            await self.model_registry.register_model(
                name=name,
                version=version,
                model_type=model_type,
                algorithm=algorithm,
                features=features,
                file_path=file_path,
                hyperparameters=hyperparameters,
                metrics=all_metrics,
            )
        
        # Load the model into memory
        await self.load_model(name, version)
        
        return {
            "success": True,
            "name": name,
            "version": version,
            "algorithm": algorithm,
            "metrics": all_metrics,
            "file_path": file_path,
        }
    
    async def unload_model(self, name: str, version: str = None):
        """Unload a model from memory"""
        if version:
            model_key = f"{name}:{version}"
        else:
            # Unload all versions
            keys_to_remove = [k for k in self.models.keys() if k.startswith(f"{name}:")]
            for key in keys_to_remove:
                del self.models[key]
            return
        
        if model_key in self.models:
            del self.models[model_key]
            logger.info(f"Unloaded model {model_key}")
    
    async def unload_all_models(self):
        """Unload all models from memory"""
        self.models.clear()
        gc.collect()
        logger.info("Unloaded all models")
    
    async def get_model_info(self, name: str, version: str = None) -> Optional[Dict[str, Any]]:
        """Get information about a model"""
        model = await self.load_model(name, version)
        if model:
            return model.get_info()
        return None
    
    async def get_all_models_info(self) -> List[Dict[str, Any]]:
        """Get information about all loaded models"""
        return [model.get_info() for model in self.models.values()]
    
    async def update_model(self, name: str, version: str, **kwargs):
        """Update model parameters"""
        model = await self.load_model(name, version)
        if not model:
            raise ValueError(f"Model {name}:{version} not found")
        
        # Update model parameters
        for key, value in kwargs.items():
            if hasattr(model, key):
                setattr(model, key, value)
            elif hasattr(model.model, key):
                setattr(model.model, key, value)
        
        # Save updated model
        if self.model_registry:
            model_info = await self.model_registry.get_model(name, version)
            if model_info:
                model.save(model_info.file_path)
    
    async def delete_model(self, name: str, version: str):
        """Delete a model"""
        # Unload from memory
        await self.unload_model(name, version)
        
        # Delete from database
        if self.model_registry:
            # Get model info first
            model_info = await self.model_registry.get_model(name, version)
            if model_info:
                # Delete file
                try:
                    import os
                    if os.path.exists(model_info.file_path):
                        os.remove(model_info.file_path)
                except Exception as e:
                    logger.error(f"Failed to delete model file: {e}")
                
                # Update status in database
                await self.model_registry.update_model_status(
                    name=name,
                    version=version,
                    status="deleted",
                )
    
    async def cleanup_old_models(self, days_to_keep: int = 30):
        """Clean up old model files and predictions"""
        if not self.model_registry:
            return
        
        # Clean up old predictions
        deleted_count = await self.model_registry.cleanup_old_predictions(days_to_keep)
        logger.info(f"Cleaned up {deleted_count} old predictions")
        
        # Clean up old model files (implement as needed)
        # This would require tracking file ages and deleting old versions
    
    async def retrain_model(
        self,
        name: str,
        version: str,
        new_data: np.ndarray,
        new_labels: np.ndarray,
        incremental: bool = True,
    ) -> Dict[str, Any]:
        """Retrain a model with new data"""
        model = await self.load_model(name, version)
        if not model:
            raise ValueError(f"Model {name}:{version} not found")
        
        if incremental:
            # Incremental training
            # This depends on the algorithm
            if hasattr(model.model, 'partial_fit'):
                model.model.partial_fit(new_data, new_labels)
            else:
                # For models without partial_fit, combine with old data
                # Would need to retrieve old training data
                pass
        else:
            # Full retraining
            # Would need to retrieve all training data
            pass
        
        # Save updated model
        if self.model_registry:
            model_info = await self.model_registry.get_model(name, version)
            if model_info:
                model.save(model_info.file_path)
                
                # Update metrics
                # Recalculate metrics with new data
                # Update in database
        
        return {"success": True, "message": f"Model {name}:{version} retrained"}
