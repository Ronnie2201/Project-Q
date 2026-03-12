"""
Hyperparameter Tuning Module
Optimizes model hyperparameters using various strategies
"""
import logging
import optuna
import mlflow
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

from config import Config
from models.base_model import BaseModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel
from models.transformer_model import TransformerModel
from utils import setup_logging, calculate_sharpe_ratio

logger = setup_logging(__name__)


class HyperparameterTuner:
    """Handles hyperparameter optimization for trading models"""
    
    def __init__(self, config: Config = None):
        """
        Initialize Hyperparameter Tuner
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        self.study = None
        self.best_params = {}
        
    def create_objective_function(self, model_type: str, X: pd.DataFrame, 
                                 y: pd.Series, cv_splits: int = 3) -> callable:
        """
        Create objective function for Optuna
        
        Args:
            model_type: Type of model to optimize
            X: Features
            y: Target
            cv_splits: Number of cross-validation splits
            
        Returns:
            Objective function
        """
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        
        def objective(trial: optuna.Trial) -> float:
            """
            Objective function for hyperparameter optimization
            
            Args:
                trial: Optuna trial object
                
            Returns:
                Cross-validation score
            """
            try:
                # Get hyperparameters based on model type
                if model_type == "xgboost":
                    params = self._get_xgboost_params(trial)
                    model = XGBoostModel(self.config, **params)
                elif model_type == "lstm":
                    params = self._get_lstm_params(trial)
                    model = LSTMModel(self.config, **params)
                elif model_type == "transformer":
                    params = self._get_transformer_params(trial)
                    model = TransformerModel(self.config, **params)
                else:
                    raise ValueError(f"Unknown model type: {model_type}")
                
                # Cross-validation
                cv_scores = []
                for train_idx, val_idx in tscv.split(X):
                    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                    
                    # Train model
                    model.fit(X_train, y_train, X_val, y_val)
                    
                    # Predict and calculate score
                    predictions = model.predict(X_val)
                    score = self._calculate_score(y_val, predictions, trial)
                    cv_scores.append(score)
                
                # Return average score
                return np.mean(cv_scores)
                
            except Exception as e:
                logger.error(f"Error in trial: {str(e)}")
                return float('inf')
        
        return objective
    
    def _get_xgboost_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Get XGBoost hyperparameters for trial
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Dictionary of hyperparameters
        """
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1),
            'reg_lambda': trial.suggest_float('reg_lambda', 0, 1)
        }
        return params
    
    def _get_lstm_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Get LSTM hyperparameters for trial
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Dictionary of hyperparameters
        """
        params = {
            'lstm_units': trial.suggest_int('lstm_units', 32, 256),
            'num_layers': trial.suggest_int('num_layers', 1, 3),
            'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
            'learning_rate': trial.suggest_float('learning_rate', 0.0001, 0.01, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128, 256]),
            'sequence_length': trial.suggest_int('sequence_length', 10, 50)
        }
        return params
    
    def _get_transformer_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """
        Get Transformer hyperparameters for trial
        
        Args:
            trial: Optuna trial object
            
        Returns:
            Dictionary of hyperparameters
        """
        params = {
            'd_model': trial.suggest_int('d_model', 64, 256),
            'nhead': trial.suggest_int('nhead', 2, 8),
            'num_encoder_layers': trial.suggest_int('num_encoder_layers', 1, 4),
            'dim_feedforward': trial.suggest_int('dim_feedforward', 128, 512),
            'dropout': trial.suggest_float('dropout', 0.1, 0.5),
            'learning_rate': trial.suggest_float('learning_rate', 0.0001, 0.001, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128]),
            'sequence_length': trial.suggest_int('sequence_length', 20, 100)
        }
        return params
    
    def _calculate_score(self, y_true: pd.Series, y_pred: pd.Series, 
                        trial: optuna.Trial = None) -> float:
        """
        Calculate optimization score
        
        Args:
            y_true: True values
            y_pred: Predicted values
            trial: Optuna trial object
            
        Returns:
            Optimization score (lower is better for RMSE)
        """
        # Calculate RMSE
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # Calculate Sharpe ratio if we have sufficient data
        if len(y_true) > 10:
            returns = y_true.pct_change().dropna()
            predicted_returns = y_pred.pct_change().dropna()
            
            # Align indices
            common_idx = returns.index.intersection(predicted_returns.index)
            if len(common_idx) > 10:
                actual_sharpe = calculate_sharpe_ratio(returns.loc[common_idx])
                predicted_sharpe = calculate_sharpe_ratio(predicted_returns.loc[common_idx])
                
                # Combine RMSE and Sharpe ratio difference
                sharpe_diff = abs(actual_sharpe - predicted_sharpe)
                combined_score = rmse * (1 + sharpe_diff)
                
                # Report intermediate value for pruning
                if trial:
                    trial.report(combined_score, step=trial.number)
                
                return combined_score
        
        return rmse
    
    def optimize(self, model_type: str, X: pd.DataFrame, y: pd.Series,
                n_trials: int = 50, cv_splits: int = 3) -> Dict[str, Any]:
        """
        Optimize hyperparameters
        
        Args:
            model_type: Type of model to optimize
            X: Features
            y: Target
            n_trials: Number of optimization trials
            cv_splits: Number of cross-validation splits
            
        Returns:
            Dictionary of best parameters
        """
        logger.info(f"Starting hyperparameter optimization for {model_type}...")
        
        try:
            # Create study
            study_name = f"{model_type}_optimization_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Configure storage for distributed optimization
            storage_url = self.config.OPTUNA_STORAGE_URL
            
            if storage_url:
                storage = optuna.storages.RDBStorage(
                    url=storage_url,
                    engine_kwargs={"pool_size": 20, "max_overflow": 0},
                )
            else:
                storage = None
            
            # Create study
            self.study = optuna.create_study(
                study_name=study_name,
                direction="minimize",
                storage=storage,
                load_if_exists=True,
                pruner=optuna.pruners.MedianPruner(
                    n_startup_trials=5,
                    n_warmup_steps=30,
                    interval_steps=10
                ),
                sampler=optuna.samplers.TPESampler(seed=42)
            )
            
            # Create objective function
            objective = self.create_objective_function(model_type, X, y, cv_splits)
            
            # Run optimization
            self.study.optimize(
                objective,
                n_trials=n_trials,
                timeout=self.config.OPTIMIZATION_TIMEOUT,
                gc_after_trial=True,
                show_progress_bar=True
            )
            
            # Get best parameters
            self.best_params = self.study.best_params
            best_value = self.study.best_value
            
            logger.info(f"Optimization completed. Best value: {best_value:.4f}")
            logger.info(f"Best parameters: {self.best_params}")
            
            # Log to MLflow
            self._log_optimization_results(model_type)
            
            return self.best_params
            
        except Exception as e:
            logger.error(f"Error during optimization: {str(e)}")
            raise
    
    def _log_optimization_results(self, model_type: str):
        """
        Log optimization results to MLflow
        
        Args:
            model_type: Type of model
        """
        if not self.config.MLFLOW_TRACKING_URI or not self.study:
            return
        
        try:
            mlflow.set_tracking_uri(self.config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(f"{self.config.EXPERIMENT_NAME}_optimization")
            
            with mlflow.start_run(run_name=f"{model_type}_optuna_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log best parameters
                mlflow.log_params(self.best_params)
                
                # Log best value
                mlflow.log_metric("best_value", self.study.best_value)
                
                # Log optimization history
                trial_values = [t.value for t in self.study.trials if t.value is not None]
                if trial_values:
                    mlflow.log_metric("mean_trial_value", np.mean(trial_values))
                    mlflow.log_metric("std_trial_value", np.std(trial_values))
                
                # Log importance
                try:
                    importance = optuna.importance.get_param_importances(self.study)
                    for param, imp in importance.items():
                        mlflow.log_metric(f"importance_{param}", imp)
                except:
                    pass
                
        except Exception as e:
            logger.warning(f"Could not log to MLflow: {str(e)}")
    
    def visualize_optimization(self, save_path: str = None):
        """
        Visualize optimization results
        
        Args:
            save_path: Path to save visualization
        """
        if not self.study:
            logger.warning("No study to visualize")
            return
        
        try:
            import plotly
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Optimization History', 'Parameter Importances',
                              'Parallel Coordinates', 'Slice Plot')
            )
            
            # Optimization History
            history_fig = optuna.visualization.plot_optimization_history(self.study)
            for trace in history_fig.data:
                fig.add_trace(trace, row=1, col=1)
            
            # Parameter Importances
            try:
                importance_fig = optuna.visualization.plot_param_importances(self.study)
                for trace in importance_fig.data:
                    fig.add_trace(trace, row=1, col=2)
            except:
                pass
            
            # Parallel Coordinates
            try:
                parallel_fig = optuna.visualization.plot_parallel_coordinate(self.study)
                for trace in parallel_fig.data:
                    fig.add_trace(trace, row=2, col=1)
            except:
                pass
            
            # Slice Plot
            try:
                slice_fig = optuna.visualization.plot_slice(self.study)
                for trace in slice_fig.data:
                    fig.add_trace(trace, row=2, col=2)
            except:
                pass
            
            # Update layout
            fig.update_layout(height=800, width=1200, showlegend=False)
            
            # Save or show
            if save_path:
                fig.write_html(str(save_path))
                logger.info(f"Visualization saved to {save_path}")
            else:
                fig.show()
                
        except ImportError:
            logger.warning("Plotly not installed. Skipping visualization.")
        except Exception as e:
            logger.error(f"Error creating visualization: {str(e)}")
    
    def run_optimization_pipeline(self, features_path: str = None, 
                                 target_path: str = None) -> Dict[str, Dict[str, Any]]:
        """
        Run complete optimization pipeline for all models
        
        Args:
            features_path: Path to features data
            target_path: Path to target data
            
        Returns:
            Dictionary of best parameters for each model
        """
        logger.info("Starting optimization pipeline...")
        
        try:
            # Load data
            if features_path and target_path:
                features = pd.read_csv(features_path, index_col=0, parse_dates=True)
                target = pd.read_csv(target_path, index_col=0, parse_dates=True).squeeze()
            else:
                # Load from processed data
                from utils import load_artifacts
                features = load_artifacts("features")
                target = load_artifacts("target")
            
            # Optimize each model
            best_params_all = {}
            
            for model_type in self.config.MODELS_TO_TUNE:
                try:
                    logger.info(f"Optimizing {model_type}...")
                    
                    # Run optimization
                    best_params = self.optimize(
                        model_type=model_type,
                        X=features,
                        y=target,
                        n_trials=self.config.OPTIMIZATION_TRIALS,
                        cv_splits=self.config.CV_SPLITS
                    )
                    
                    best_params_all[model_type] = best_params
                    
                    # Save visualization
                    viz_path = self.config.ARTIFACTS_PATH / f"{model_type}_optimization.html"
                    self.visualize_optimization(viz_path)
                    
                except Exception as e:
                    logger.error(f"Error optimizing {model_type}: {str(e)}")
                    continue
            
            # Save best parameters
            from utils import save_artifacts
            save_artifacts(best_params_all, "best_parameters")
            
            logger.info("Optimization pipeline completed successfully")
            
            return best_params_all
            
        except Exception as e:
            logger.error(f"Error in optimization pipeline: {str(e)}")
            raise
