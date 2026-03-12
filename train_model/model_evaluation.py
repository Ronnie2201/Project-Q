"""
Model Evaluation Module
Evaluates trained models on various metrics
"""
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta
from scipy import stats
import json

from config import Config
from models.base_model import BaseModel
from utils import setup_logging, save_artifacts, load_artifacts, calculate_sharpe_ratio

logger = setup_logging(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation for trading strategies"""
    
    def __init__(self, config: Config = None):
        """
        Initialize Model Evaluator
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        self.evaluation_results = {}
        self.visualizations = {}
        
    def load_model(self, model_path: str) -> BaseModel:
        """
        Load trained model
        
        Args:
            model_path: Path to saved model
            
        Returns:
            Loaded model
        """
        try:
            # This is a placeholder - actual loading depends on model type
            import joblib
            model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def calculate_metrics(self, y_true: pd.Series, y_pred: pd.Series,
                         predictions: pd.Series = None) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            y_true: True values
            y_pred: Predicted values
            predictions: Trading predictions (optional)
            
        Returns:
            Dictionary of metrics
        """
        from sklearn.metrics import (
            mean_squared_error, mean_absolute_error, r2_score,
            mean_absolute_percentage_error, explained_variance_score
        )
        
        metrics = {}
        
        try:
            # Regression metrics
            metrics['mse'] = mean_squared_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['mape'] = mean_absolute_percentage_error(y_true, y_pred) * 100
            metrics['r2'] = r2_score(y_true, y_pred)
            metrics['evs'] = explained_variance_score(y_true, y_pred)
            
            # Trading-specific metrics
            if len(y_true) > 1:
                returns = y_true.pct_change().dropna()
                predicted_returns = y_pred.pct_change().dropna()
                
                # Align indices
                common_idx = returns.index.intersection(predicted_returns.index)
                if len(common_idx) > 10:
                    actual_returns = returns.loc[common_idx]
                    pred_returns = predicted_returns.loc[common_idx]
                    
                    # Calculate correlation
                    metrics['return_correlation'] = actual_returns.corr(pred_returns)
                    
                    # Calculate Sharpe ratios
                    metrics['actual_sharpe'] = calculate_sharpe_ratio(actual_returns)
                    metrics['predicted_sharpe'] = calculate_sharpe_ratio(pred_returns)
                    
                    # Calculate information ratio
                    tracking_error = np.std(actual_returns - pred_returns)
                    if tracking_error > 0:
                        metrics['information_ratio'] = (
                            metrics['actual_sharpe'] - metrics['predicted_sharpe']
                        ) / tracking_error
                    
                    # Calculate hit rate for direction prediction
                    direction_correct = (
                        (actual_returns > 0) == (pred_returns > 0)
                    ).sum() / len(actual_returns)
                    metrics['direction_accuracy'] = direction_correct
            
            # Statistical tests
            if len(y_true) > 30:
                # Normality test on residuals
                residuals = y_true - y_pred
                _, p_value = stats.shapiro(residuals[:5000])  # Shapiro works up to 5000 samples
                metrics['normality_p_value'] = p_value
                
                # Stationarity test (ADF)
                from statsmodels.tsa.stattools import adfuller
                result = adfuller(residuals)
                metrics['adf_statistic'] = result[0]
                metrics['adf_p_value'] = result[1]
            
        except Exception as e:
            logger.error(f"Error calculating metrics: {str(e)}")
        
        return metrics
    
    def backtest_strategy(self, model: BaseModel, X_test: pd.DataFrame,
                         y_test: pd.Series, initial_capital: float = 10000.0,
                         transaction_cost: float = 0.001) -> Dict[str, Any]:
        """
        Backtest trading strategy
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            initial_capital: Initial capital
            transaction_cost: Transaction cost percentage
            
        Returns:
            Backtest results
        """
        try:
            # Get predictions
            predictions = model.predict(X_test)
            
            # Create trading signals
            # Simple strategy: Buy if predicted return > threshold, Sell if < -threshold
            threshold = np.std(predictions) * 0.5
            signals = pd.Series(0, index=predictions.index)
            signals[predictions > threshold] = 1  # Buy
            signals[predictions < -threshold] = -1  # Sell
            
            # Calculate returns
            returns = y_test.pct_change().shift(-1)  # Next period returns
            
            # Align signals with returns
            signals = signals.shift(1).fillna(0)  # Trade based on previous prediction
            
            # Calculate strategy returns
            strategy_returns = signals * returns
            
            # Apply transaction costs
            trades = signals.diff().fillna(0).abs()
            strategy_returns = strategy_returns - trades * transaction_cost
            
            # Calculate equity curve
            equity = initial_capital * (1 + strategy_returns.fillna(0)).cumprod()
            
            # Calculate performance metrics
            total_return = (equity.iloc[-1] / initial_capital - 1) * 100
            volatility = strategy_returns.std() * np.sqrt(252) * 100
            sharpe_ratio = calculate_sharpe_ratio(strategy_returns, annualization=252)
            
            # Maximum drawdown
            rolling_max = equity.cummax()
            drawdown = (equity - rolling_max) / rolling_max * 100
            max_drawdown = drawdown.min()
            
            # Win rate
            winning_trades = (strategy_returns > 0).sum()
            total_trades = (signals != 0).sum()
            win_rate = winning_trades / total_trades * 100 if total_trades > 0 else 0
            
            # Profit factor
            gross_profit = strategy_returns[strategy_returns > 0].sum()
            gross_loss = abs(strategy_returns[strategy_returns < 0].sum())
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
            
            results = {
                'equity_curve': equity,
                'strategy_returns': strategy_returns,
                'signals': signals,
                'total_return': total_return,
                'volatility': volatility,
                'sharpe_ratio': sharpe_ratio,
                'max_drawdown': max_drawdown,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'total_trades': int(total_trades)
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Error in backtesting: {str(e)}")
            return {}
    
    def create_confusion_matrix(self, y_true: pd.Series, y_pred: pd.Series,
                               threshold: float = 0.0) -> pd.DataFrame:
        """
        Create confusion matrix for direction prediction
        
        Args:
            y_true: True returns
            y_pred: Predicted returns
            threshold: Threshold for direction classification
            
        Returns:
            Confusion matrix
        """
        # Convert returns to direction
        true_direction = (y_true > threshold).astype(int)
        pred_direction = (y_pred > threshold).astype(int)
        
        # Create confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(true_direction, pred_direction)
        
        return pd.DataFrame(
            cm,
            index=['Actual Down', 'Actual Up'],
            columns=['Predicted Down', 'Predicted Up']
        )
    
    def generate_report(self, model_name: str, metrics: Dict[str, float],
                       backtest_results: Dict[str, Any] = None) -> str:
        """
        Generate comprehensive evaluation report
        
        Args:
            model_name: Name of the model
            metrics: Evaluation metrics
            backtest_results: Backtesting results
            
        Returns:
            Formatted report
        """
        report = f"""
        MODEL EVALUATION REPORT
        =======================
        Model: {model_name}
        Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        REGRESSION METRICS:
        -------------------
        RMSE: {metrics.get('rmse', 'N/A'):.6f}
        MAE: {metrics.get('mae', 'N/A'):.6f}
        R² Score: {metrics.get('r2', 'N/A'):.4f}
        MAPE: {metrics.get('mape', 'N/A'):.2f}%
        
        TRADING METRICS:
        ----------------
        Return Correlation: {metrics.get('return_correlation', 'N/A'):.4f}
        Direction Accuracy: {metrics.get('direction_accuracy', 'N/A'):.2%}
        Actual Sharpe Ratio: {metrics.get('actual_sharpe', 'N/A'):.4f}
        Predicted Sharpe Ratio: {metrics.get('predicted_sharpe', 'N/A'):.4f}
        """
        
        if backtest_results:
            report += f"""
            BACKTEST RESULTS:
            -----------------
            Total Return: {backtest_results.get('total_return', 'N/A'):.2f}%
            Annual Volatility: {backtest_results.get('volatility', 'N/A'):.2f}%
            Sharpe Ratio: {backtest_results.get('sharpe_ratio', 'N/A'):.4f}
            Max Drawdown: {backtest_results.get('max_drawdown', 'N/A'):.2f}%
            Win Rate: {backtest_results.get('win_rate', 'N/A'):.2f}%
            Profit Factor: {backtest_results.get('profit_factor', 'N/A'):.4f}
            Total Trades: {backtest_results.get('total_trades', 'N/A')}
            """
        
        # Statistical tests
        if 'normality_p_value' in metrics:
            report += f"""
            STATISTICAL TESTS:
            ------------------
            Normality Test (p-value): {metrics.get('normality_p_value', 'N/A'):.4f}
            ADF Test (p-value): {metrics.get('adf_p_value', 'N/A'):.4f}
            """
        
        return report
    
    def plot_results(self, y_true: pd.Series, y_pred: pd.Series,
                    backtest_results: Dict[str, Any] = None,
                    save_dir: str = None):
        """
        Plot evaluation results
        
        Args:
            y_true: True values
            y_pred: Predicted values
            backtest_results: Backtesting results
            save_dir: Directory to save plots
        """
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
            fig, axes = plt.subplots(3, 2, figsize=(15, 12))
            
            # Plot 1: True vs Predicted
            axes[0, 0].scatter(y_true, y_pred, alpha=0.5, s=10)
            axes[0, 0].plot([y_true.min(), y_true.max()], 
                           [y_true.min(), y_true.max()], 'r--', lw=2)
            axes[0, 0].set_xlabel('True Values')
            axes[0, 0].set_ylabel('Predicted Values')
            axes[0, 0].set_title('True vs Predicted Values')
            axes[0, 0].grid(True, alpha=0.3)
            
            # Plot 2: Residuals
            residuals = y_true - y_pred
            axes[0, 1].scatter(y_pred, residuals, alpha=0.5, s=10)
            axes[0, 1].axhline(y=0, color='r', linestyle='--')
            axes[0, 1].set_xlabel('Predicted Values')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Residual Plot')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Plot 3: Time Series
            axes[1, 0].plot(y_true.index[-500:], y_true.values[-500:], 
                           label='True', alpha=0.7)
            axes[1, 0].plot(y_true.index[-500:], y_pred.values[-500:], 
                           label='Predicted', alpha=0.7)
            axes[1, 0].set_xlabel('Time')
            axes[1, 0].set_ylabel('Value')
            axes[1, 0].set_title('Time Series Comparison (Last 500 samples)')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Plot 4: Distribution of Returns
            if len(y_true) > 1:
                true_returns = y_true.pct_change().dropna()
                pred_returns = y_pred.pct_change().dropna()
                
                axes[1, 1].hist(true_returns, bins=50, alpha=0.5, 
                               label='True Returns', density=True)
                axes[1, 1].hist(pred_returns, bins=50, alpha=0.5, 
                               label='Predicted Returns', density=True)
                axes[1, 1].set_xlabel('Returns')
                axes[1, 1].set_ylabel('Density')
                axes[1, 1].set_title('Return Distributions')
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)
            
            # Plot 5: Backtest Equity Curve
            if backtest_results and 'equity_curve' in backtest_results:
                equity = backtest_results['equity_curve']
                axes[2, 0].plot(equity.index, equity.values)
                axes[2, 0].set_xlabel('Date')
                axes[2, 0].set_ylabel('Equity')
                axes[2, 0].set_title('Equity Curve')
                axes[2, 0].grid(True, alpha=0.3)
                
                # Add drawdown
                rolling_max = equity.cummax()
                drawdown = (equity - rolling_max) / rolling_max * 100
                axes[2, 1].fill_between(drawdown.index, drawdown.values, 0, 
                                       color='red', alpha=0.3)
                axes[2, 1].set_xlabel('Date')
                axes[2, 1].set_ylabel('Drawdown (%)')
                axes[2, 1].set_title('Drawdown')
                axes[2, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_dir:
                plot_path = self.config.ARTIFACTS_PATH / "evaluation_plots.png"
                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                logger.info(f"Plots saved to {plot_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error plotting results: {str(e)}")
    
    def run_evaluation_pipeline(self, model_path: str = None, 
                               features_path: str = None, 
                               target_path: str = None) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline
        
        Args:
            model_path: Path to saved model
            features_path: Path to features data
            target_path: Path to target data
            
        Returns:
            Evaluation results
        """
        logger.info("Starting evaluation pipeline...")
        
        try:
            # Load data
            if features_path and target_path:
                X_test = pd.read_csv(features_path, index_col=0, parse_dates=True)
                y_test = pd.read_csv(target_path, index_col=0, parse_dates=True).squeeze()
            else:
                # Load from test data
                from model_training import ModelTrainer
                trainer = ModelTrainer(self.config)
                _, X_test, _, y_test = trainer.prepare_data(
                    load_artifacts("features"),
                    load_artifacts("target")
                )
            
            # Load model
            if model_path:
                model = self.load_model(model_path)
            else:
                # Load best model
                best_model_path = self.config.MODEL_SAVE_PATH / "best_model.pkl"
                model = self.load_model(str(best_model_path))
            
            # Get predictions
            predictions = model.predict(X_test)
            
            # Calculate metrics
            metrics = self.calculate_metrics(y_test, predictions)
            
            # Run backtest
            backtest_results = self.backtest_strategy(model, X_test, y_test)
            
            # Generate confusion matrix
            confusion_matrix = self.create_confusion_matrix(
                y_test.pct_change().dropna(),
                predictions.pct_change().dropna()
            )
            
            # Generate report
            report = self.generate_report(
                model.__class__.__name__,
                metrics,
                backtest_results
            )
            
            # Print report
            logger.info(f"\n{report}")
            
            # Save report
            report_path = self.config.ARTIFACTS_PATH / "evaluation_report.txt"
            with open(report_path, 'w') as f:
                f.write(report)
            
            # Plot results
            self.plot_results(y_test, predictions, backtest_results, 
                            save_dir=str(self.config.ARTIFACTS_PATH))
            
            # Combine all results
            evaluation_results = {
                'metrics': metrics,
                'backtest_results': backtest_results,
                'confusion_matrix': confusion_matrix.to_dict(),
                'report': report
            }
            
            # Save results
            save_artifacts(evaluation_results, "evaluation_results")
            
            logger.info("Evaluation pipeline completed successfully")
            
            return evaluation_results
            
        except Exception as e:
            logger.error(f"Error in evaluation pipeline: {str(e)}")
            raise
