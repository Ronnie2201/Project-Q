"""
Script for evaluating trained models.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import json
import yaml
from datetime import datetime
import logging
import warnings
warnings.filterwarnings('ignore')

from config import Config
from model_evaluation import ModelEvaluator
from utils import setup_logging, create_directory, load_model

logger = logging.getLogger(__name__)


def evaluate_model(model_path: str,
                   data_path: Optional[str] = None,
                   config_path: Optional[str] = None,
                   output_dir: Optional[str] = None,
                   **kwargs) -> Dict[str, Any]:
    """
    Evaluate a trained model.
    
    Args:
        model_path: Path to trained model file
        data_path: Path to evaluation data file
        config_path: Path to configuration file
        output_dir: Output directory for evaluation results
        **kwargs: Additional parameters
        
    Returns:
        Dictionary containing evaluation results
    """
    setup_logging()
    logger.info(f"Starting model evaluation for: {model_path}")
    
    # Load configuration
    if config_path:
        config = Config(config_path)
    else:
        config = Config()
    
    # Set output directory
    if output_dir is None:
        # Create evaluation directory next to model
        model_dir = os.path.dirname(model_path)
        output_dir = os.path.join(model_dir, 'evaluation')
    create_directory(output_dir)
    
    # Load model
    logger.info(f"Loading model from: {model_path}")
    model = load_model(model_path)
    
    # Load evaluation data
    if data_path is None:
        # Try to find test data in model directory
        model_dir = os.path.dirname(model_path)
        
        # Look for test data
        test_data_candidates = [
            os.path.join(model_dir, 'test_data.csv'),
            os.path.join(model_dir, '..', 'processed_data.csv'),
            os.path.join(config.PROCESSED_DATA_DIR, 'test_data.csv')
        ]
        
        for candidate in test_data_candidates:
            if os.path.exists(candidate):
                data_path = candidate
                break
        
        if data_path is None:
            # Load from processed data directory
            processed_dir = config.PROCESSED_DATA_DIR
            processed_files = [f for f in os.listdir(processed_dir) 
                             if f.startswith('processed_data') and f.endswith('.csv')]
            
            if not processed_files:
                raise FileNotFoundError("No evaluation data found")
            
            processed_files.sort(reverse=True)
            data_path = os.path.join(processed_dir, processed_files[0])
    
    logger.info(f"Loading evaluation data from: {data_path}")
    data = pd.read_csv(data_path)
    
    # Initialize evaluator
    evaluator = ModelEvaluator(config)
    
    # Prepare data
    X = data.drop(columns=['target']) if 'target' in data.columns else data
    y = data['target'] if 'target' in data.columns else None
    
    # If no target, we can only do inference
    if y is None:
        logger.warning("No target variable found. Performing inference only.")
        predictions = model.predict(X) if hasattr(model, 'predict') else None
        
        results = {
            'model_path': model_path,
            'data_path': data_path,
            'predictions': predictions.tolist() if predictions is not None else None,
            'evaluation_metrics': {},
            'has_target': False
        }
        
    else:
        # Split data if needed
        test_size = kwargs.get('test_size', 0.2)
        if test_size > 0:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=config.RANDOM_SEED
            )
        else:
            X_train, X_test, y_train, y_test = X, X, y, y
        
        # Evaluate model
        logger.info("Evaluating model performance...")
        evaluation_results = evaluator.evaluate_model(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            detailed=True
        )
        
        # Generate report
        report = evaluator.generate_report(evaluation_results)
        
        # Generate visualizations
        plots_dir = os.path.join(output_dir, 'plots')
        create_directory(plots_dir)
        
        generate_visualizations(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            evaluation_results=evaluation_results,
            output_dir=plots_dir,
            config=config
        )
        
        # Save results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save evaluation results
        results_path = os.path.join(output_dir, f'evaluation_results_{timestamp}.json')
        with open(results_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2)
        
        # Save report
        report_path = os.path.join(output_dir, f'evaluation_report_{timestamp}.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        
        # Save predictions
        predictions = model.predict(X_test) if hasattr(model, 'predict') else None
        if predictions is not None:
            pred_df = pd.DataFrame({
                'actual': y_test,
                'predicted': predictions.flatten() if predictions.ndim > 1 else predictions
            })
            
            predictions_path = os.path.join(output_dir, f'predictions_{timestamp}.csv')
            pred_df.to_csv(predictions_path, index=False)
        
        results = {
            'model_path': model_path,
            'data_path': data_path,
            'evaluation_results': evaluation_results,
            'report': report,
            'results_path': results_path,
            'report_path': report_path,
            'predictions_path': predictions_path if 'predictions_path' in locals() else None,
            'has_target': True
        }
        
        logger.info(f"Evaluation completed. Results saved to: {output_dir}")
    
    return results


def generate_visualizations(model: Any,
                           X_train: np.ndarray,
                           y_train: np.ndarray,
                           X_test: np.ndarray,
                           y_test: np.ndarray,
                           evaluation_results: Dict[str, Any],
                           output_dir: str,
                           config: Config):
    """
    Generate evaluation visualizations.
    
    Args:
        model: Trained model
        X_train: Training features
        y_train: Training targets
        X_test: Test features
        y_test: Test targets
        evaluation_results: Evaluation results dictionary
        output_dir: Output directory for plots
        config: Configuration object
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")
    
    # 1. Prediction vs Actual Scatter Plot
    plt.figure(figsize=(12, 5))
    
    # Training predictions
    train_pred = model.predict(X_train) if hasattr(model, 'predict') else None
    test_pred = model.predict(X_test) if hasattr(model, 'predict') else None
    
    if train_pred is not None and test_pred is not None:
        plt.subplot(1, 2, 1)
        plt.scatter(y_train, train_pred, alpha=0.5, s=10)
        
        # Perfect prediction line
        min_val = min(y_train.min(), train_pred.min())
        max_val = max(y_train.max(), train_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        
        plt.xlabel('Actual Values (Train)')
        plt.ylabel('Predicted Values (Train)')
        plt.title('Training Set: Predicted vs Actual')
        plt.grid(True, alpha=0.3)
        
        # Test predictions
        plt.subplot(1, 2, 2)
        plt.scatter(y_test, test_pred, alpha=0.5, s=10)
        
        min_val = min(y_test.min(), test_pred.min())
        max_val = max(y_test.max(), test_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        
        plt.xlabel('Actual Values (Test)')
        plt.ylabel('Predicted Values (Test)')
        plt.title('Test Set: Predicted vs Actual')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'prediction_vs_actual.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. Residuals Plot
    if test_pred is not None:
        plt.figure(figsize=(12, 5))
        
        residuals = y_test - test_pred.flatten() if test_pred.ndim > 1 else y_test - test_pred
        
        plt.subplot(1, 2, 1)
        plt.scatter(test_pred, residuals, alpha=0.5, s=10)
        plt.axhline(y=0, color='r', linestyle='--', lw=2)
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted Values')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Distribution of Residuals')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'residuals_analysis.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    # 3. Error Distribution
    if test_pred is not None:
        errors = np.abs(y_test - test_pred.flatten() if test_pred.ndim > 1 else y_test - test_pred)
        
        plt.figure(figsize=(10, 6))
        plt.hist(errors, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Absolute Error')
        plt.ylabel('Frequency')
        plt.title('Distribution of Absolute Errors')
        plt.grid(True, alpha=0.3)
        
        # Add vertical lines for metrics
        mean_error = np.mean(errors)
        median_error = np.median(errors)
        
        plt.axvline(mean_error, color='r', linestyle='--', label=f'Mean: {mean_error:.2f}')
        plt.axvline(median_error, color='g', linestyle='--', label=f'Median: {median_error:.2f}')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'error_distribution.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Feature Importance (if available)
    if hasattr(model, 'feature_importances_'):
        plt.figure(figsize=(12, 8))
        
        try:
            if hasattr(model, 'get_feature_importance'):
                importances = model.get_feature_importance()
            else:
                importances = model.feature_importances_
            
            # Get feature names
            if hasattr(X_train, 'columns'):
                feature_names = X_train.columns.tolist()
            else:
                feature_names = [f'Feature_{i}' for i in range(X_train.shape[1])]
            
            # Sort importances
            indices = np.argsort(importances)[::-1]
            top_n = min(20, len(indices))
            
            plt.barh(range(top_n), importances[indices[:top_n]])
            plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]])
            plt.xlabel('Feature Importance')
            plt.title(f'Top {top_n} Feature Importances')
            plt.gca().invert_yaxis()
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'feature_importance.png'),
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.warning(f"Could not plot feature importance: {e}")
    
    # 5. Learning Curve (if available in evaluation results)
    if 'learning_curve' in evaluation_results:
        learning_curve = evaluation_results['learning_curve']
        
        plt.figure(figsize=(10, 6))
        
        train_scores = learning_curve.get('train_scores', [])
        val_scores = learning_curve.get('val_scores', [])
        train_sizes = learning_curve.get('train_sizes', range(1, len(train_scores) + 1))
        
        plt.plot(train_sizes, train_scores, 'o-', label='Training Score')
        plt.plot(train_sizes, val_scores, 'o-', label='Validation Score')
        
        plt.xlabel('Training Set Size')
        plt.ylabel('Score')
        plt.title('Learning Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'learning_curve.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()


def compare_multiple_models(model_paths: List[str],
                           data_path: Optional[str] = None,
                           config_path: Optional[str] = None,
                           output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Compare multiple trained models.
    
    Args:
        model_paths: List of paths to trained models
        data_path: Path to evaluation data file
        config_path: Path to configuration file
        output_dir: Output directory for comparison results
        
    Returns:
        Comparison results dictionary
    """
    logger.info(f"Comparing {len(model_paths)} models")
    
    comparison_results = {}
    
    for model_path in model_paths:
        try:
            model_name = os.path.basename(os.path.dirname(model_path))
            logger.info(f"Evaluating model: {model_name}")
            
            results = evaluate_model(
                model_path=model_path,
                data_path=data_path,
                config_path=config_path,
                output_dir=os.path.join(output_dir, model_name) if output_dir else None
            )
            
            if results['has_target']:
                comparison_results[model_name] = {
                    'metrics': results['evaluation_results']['test_metrics'],
                    'model_path': model_path,
                    'results_path': results.get('results_path', None)
                }
            else:
                comparison_results[model_name] = {
                    'error': 'No target variable for evaluation',
                    'model_path': model_path
                }
                
        except Exception as e:
            logger.error(f"Failed to evaluate model {model_path}: {e}")
            comparison_results[os.path.basename(model_path)] = {'error': str(e)}
    
    # Generate comparison report
    if output_dir and any('metrics' in r for r in comparison_results.values()):
        create_directory(output_dir)
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in comparison_results.items():
            if 'metrics' in results:
                row = {'Model': model_name}
                row.update(results['metrics'])
                comparison_data.append(row)
        
        if comparison_data:
            df_comparison = pd.DataFrame(comparison_data)
            
            # Save comparison table
            comparison_path = os.path.join(output_dir, 'model_comparison.csv')
            df_comparison.to_csv(comparison_path, index=False)
            
            # Create visualization
            import matplotlib.pyplot as plt
            
            metrics_to_plot = ['rmse', 'mae', 'r2', 'mape']
            available_metrics = [m for m in metrics_to_plot if m in df_comparison.columns]
            
            if available_metrics:
                fig, axes = plt.subplots(len(available_metrics), 1, 
                                       figsize=(12, 4 * len(available_metrics)))
                
                if len(available_metrics) == 1:
                    axes = [axes]
                
                for idx, metric in enumerate(available_metrics):
                    ax = axes[idx]
                    sorted_df = df_comparison.sort_values(metric, 
                                                         ascending=(metric != 'r2'))
                    
                    bars = ax.barh(sorted_df['Model'], sorted_df[metric])
                    ax.set_xlabel(metric.upper())
                    ax.set_title(f'Model Comparison - {metric.upper()}')
                    
                    # Add value labels
                    for bar in bars:
                        width = bar.get_width()
                        ax.text(width, bar.get_y() + bar.get_height()/2,
                               f'{width:.4f}', ha='left', va='center')
                
                plt.tight_layout()
                comparison_plot_path = os.path.join(output_dir, 'model_comparison.png')
                plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                logger.info(f"Model comparison saved to: {output_dir}")
    
    return comparison_results


def main():
    """Main function for standalone script execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained ML models')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model file')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to evaluation data file')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for evaluation results')
    parser.add_argument('--compare', type=str, nargs='+',
                       help='Compare multiple models (provide multiple model paths)')
    
    args = parser.parse_args()
    
    try:
        if args.compare:
            # Compare multiple models
            results = compare_multiple_models(
                model_paths=args.compare,
                data_path=args.data,
                config_path=args.config,
                output_dir=args.output
            )
            
            print("\nModel Comparison Results:")
            for model_name, model_results in results.items():
                print(f"\n{model_name}:")
                if 'metrics' in model_results:
                    for metric, value in model_results['metrics'].items():
                        print(f"  {metric}: {value:.4f}")
                elif 'error' in model_results:
                    print(f"  Error: {model_results['error']}")
                    
        else:
            # Evaluate single model
            results = evaluate_model(
                model_path=args.model,
                data_path=args.data,
                config_path=args.config,
                output_dir=args.output
            )
            
            print("\nEvaluation Results:")
            print(f"Model: {args.model}")
            
            if results['has_target']:
                eval_results = results['evaluation_results']
                print("\nTest Metrics:")
                for metric, value in eval_results['test_metrics'].items():
                    print(f"  {metric}: {value:.4f}")
                
                if 'results_path' in results:
                    print(f"\nDetailed results saved to: {results['results_path']}")
            else:
                print("No target variable found. Inference only.")
                if results['predictions']:
                    print(f"Generated {len(results['predictions'])} predictions")
        
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}")
        raise


if __name__ == '__main__':
    main()
