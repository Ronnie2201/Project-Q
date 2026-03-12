"""
Model Training Module
Trains machine learning models for trading predictions
"""
import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
import joblib
from datetime import datetime
import mlflow
import mlflow.sklearn
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from config import Config
from models.base_model import BaseModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel
from models.transformer_model import TransformerModel
from models.ensemble_model import EnsembleModel
from utils import setup_logging, save_artifacts, load_artifacts

logger = setup_logging(__name__)


class ModelTrainer:
    """Handles model training pipeline"""
    
    def __init__(self, config: Config = None):
        """
        Initialize Model Trainer
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        self.models = {}
        self.training_history = {}
        
    def prepare_data(self, features: pd.DataFrame, target: pd.Series) -> Tuple:
        """
        Prepare data for training
        
        Args:
            features: Feature dataframe
            target: Target series
            
        Returns:
            Tuple of train and test splits
        """
        # Calculate split index
        split_idx = int(len(features) * (1 - self.config.TEST_SIZE))
        
        # Split data
        X_train = features.iloc[:split_idx]
        X_test = features.iloc[split_idx:]
        y_train = target.iloc[:split_idx]
        y_test = target.iloc[split_idx:]
        
        logger.info(f"Data split - Train: {len(X_train)}, Test: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, model_type: str, X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame = None, y_val: pd.Series = None) -> BaseModel:
        """
        Train a specific model type
        
        Args:
            model_type: Type of model to train
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            Trained model
        """
        logger.info(f"Training {model_type} model...")
        
        # Initialize model based on type
        if model_type == "xgboost":
            model = XGBoostModel(self.config)
        elif model_type == "lstm":
            model = LSTMModel(self.config)
        elif model_type == "transformer":
            model = TransformerModel(self.config)
        elif model_type == "ensemble":
            model = EnsembleModel(self.config)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        model.fit(X_train, y_train, X_val, y_val)
        
        # Store model
        self.models[model_type] = model
        self.training_history[model_type] = model.get_training_history()
        
        logger.info(f"{model_type} model trained successfully")
        
        return model
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame = None, y_val: pd.Series = None) -> Dict[str, BaseModel]:
        """
        Train all configured models
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            Dictionary of trained models
        """
        trained_models = {}
        
        for model_type in self.config.MODELS_TO_TRAIN:
            try:
                model = self.train_model(model_type, X_train, y_train, X_val, y_val)
                trained_models[model_type] = model
                
                # Save individual model
                self.save_model(model, model_type)
                
            except Exception as e:
                logger.error(f"Error training {model_type}: {str(e)}")
                continue
        
        return trained_models
    
    def evaluate_model(self, model: BaseModel, X_test: pd.DataFrame, 
                      y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary of evaluation metrics
        """
        try:
            # Make predictions
            predictions = model.predict(X_test)
            
            # Calculate metrics
            metrics = {
                'mse': mean_squared_error(y_test, predictions),
                'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
                'mae': mean_absolute_error(y_test, predictions),
                'r2': r2_score(y_test, predictions),
                'mape': np.mean(np.abs((y_test - predictions) / y_test)) * 100
            }
            
            # Add model-specific metrics if available
            model_metrics = model.evaluate(X_test, y_test)
            if model_metrics:
                metrics.update(model_metrics)
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating model: {str(e)}")
            return {}
    
    def save_model(self, model: BaseModel, model_name: str):
        """
        Save trained model
        
        Args:
            model: Trained model
            model_name: Name of the model
        """
        try:
            # Create models directory if it doesn't exist
            models_dir = self.config.MODEL_SAVE_PATH
            models_dir.mkdir(parents=True, exist_ok=True)
            
            # Save model
            model_path = models_dir / f"{model_name}_model.pkl"
            model.save(model_path)
            
            logger.info(f"Model saved to {model_path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
    
    def log_to_mlflow(self, model: BaseModel, model_type: str, 
                     metrics: Dict[str, float], params: Dict[str, Any]):
        """
        Log model and metrics to MLflow
        
        Args:
            model: Trained model
            model_type: Type of model
            metrics: Evaluation metrics
            params: Model parameters
        """
        if not self.config.MLFLOW_TRACKING_URI:
            return
        
        try:
            mlflow.set_tracking_uri(self.config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(self.config.EXPERIMENT_NAME)
            
            with mlflow.start_run(run_name=f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log parameters
                mlflow.log_params(params)
                
                # Log metrics
                mlflow.log_metrics(metrics)
                
                # Log model
                if model_type == "xgboost":
                    mlflow.xgboost.log_model(model.model, "model")
                elif model_type == "lstm":
                    mlflow.keras.log_model(model.model, "model")
                
                # Log artifacts
                mlflow.log_artifact(str(self.config.LOG_FILE))
                
        except Exception as e:
            logger.error(f"Error logging to MLflow: {str(e)}")
    
    def run_training_pipeline(self, features_path: str = None, target_path: str = None):
        """
        Run complete training pipeline
        
        Args:
            features_path: Path to features data
            target_path: Path to target data
        """
        logger.info("Starting training pipeline...")
        
        try:
            # Load data
            if features_path and target_path:
                features = pd.read_csv(features_path, index_col=0, parse_dates=True)
                target = pd.read_csv(target_path, index_col=0, parse_dates=True).squeeze()
            else:
                # Load from processed data
                features = load_artifacts("features")
                target = load_artifacts("target")
            
            # Prepare data
            X_train, X_test, y_train, y_test = self.prepare_data(features, target)
            
            # Train models
            trained_models = self.train_all_models(X_train, y_train)
            
            # Evaluate models
            evaluation_results = {}
            for model_type, model in trained_models.items():
                metrics = self.evaluate_model(model, X_test, y_test)
                evaluation_results[model_type] = metrics
                
                # Log to MLflow
                self.log_to_mlflow(model, model_type, metrics, model.get_params())
                
                logger.info(f"{model_type} metrics: {metrics}")
            
            # Save evaluation results
            save_artifacts(evaluation_results, "evaluation_results")
            
            # Select best model
            best_model_type = self.select_best_model(evaluation_results)
            best_model = trained_models.get(best_model_type)
            
            if best_model:
                # Save best model
                self.save_model(best_model, "best_model")
                logger.info(f"Best model selected: {best_model_type}")
            
            logger.info("Training pipeline completed successfully")
            
        except Exception as e:
            logger.error(f"Error in training pipeline: {str(e)}")
            raise
    
    def select_best_model(self, evaluation_results: Dict[str, Dict[str, float]]) -> str:
        """
        Select the best model based on evaluation metrics
        
        Args:
            evaluation_results: Dictionary of evaluation results
            
        Returns:
            Name of the best model
        """
        if not evaluation_results:
            return None
        
        # Use RMSE as primary metric (lower is better)
        best_model = None
        best_rmse = float('inf')
        
        for model_type, metrics in evaluation_results.items():
            if 'rmse' in metrics and metrics['rmse'] < best_rmse:
                best_rmse = metrics['rmse']
                best_model = model_type
        
        return best_model
