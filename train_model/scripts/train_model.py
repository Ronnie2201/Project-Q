"""
Script for training ML models.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import yaml
import json
from datetime import datetime
import logging
import warnings
warnings.filterwarnings('ignore')

from config import Config
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator
from hyperparameter_tuning import HyperparameterTuner
from utils import setup_logging, create_directory, save_artifacts

logger = logging.getLogger(__name__)


def train_model(data_path: Optional[str] = None,
                config_path: Optional[str] = None,
                model_type: str = 'xgboost',
                output_dir: Optional[str] = None,
                tune_hyperparams: bool = False,
                cross_validate: bool = True,
                **kwargs) -> Dict[str, Any]:
    """
    Train machine learning model.
    
    Args:
        data_path: Path to processed data file
        config_path: Path to configuration file
        model_type: Type of model to train
        output_dir: Output directory for model artifacts
        tune_hyperparams: Whether to perform hyperparameter tuning
        cross_validate: Whether to use cross-validation
        **kwargs: Additional parameters
        
    Returns:
        Dictionary containing training results and artifacts
    """
    setup_logging()
    logger.info(f"Starting model training for {model_type}")
    
    # Load configuration
    if config_path:
        config = Config(config_path)
    else:
        config = Config()
    
    # Set output directory
    if output_dir is None:
        output_dir = config.MODELS_DIR
    create_directory(output_dir)
    
    # Load data
    if data_path is None:
        # Find latest processed data file
        processed_dir = config.PROCESSED_DATA_DIR
        processed_files = [f for f in os.listdir(processed_dir) 
                         if f.startswith('processed_data') and f.endswith('.csv')]
        
        if not processed_files:
            raise FileNotFoundError(f"No processed data files found in {processed_dir}")
        
        processed_files.sort(reverse=True)
        data_path = os.path.join(processed_dir, processed_files[0])
    
    logger.info(f"Loading data from: {data_path}")
    data = pd.read_csv(data_path)
    
    # Initialize model trainer
    trainer = ModelTrainer(config)
    
    # Prepare data
    logger.info("Preparing data for training...")
    X_train, X_test, y_train, y_test = trainer.prepare_data(data)
    
    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Test set: {X_test.shape}")
    
    # Hyperparameter tuning
    best_params = None
    if tune_hyperparams:
        logger.info("Performing hyperparameter tuning...")
        tuner = HyperparameterTuner(config)
        
        best_params = tuner.tune_hyperparameters(
            model_type=model_type,
            X=X_train,
            y=y_train,
            cv_folds=5,
            n_trials=kwargs.get('n_trials', 50)
        )
        
        logger.info(f"Best hyperparameters: {best_params}")
    
    # Train model
    logger.info(f"Training {model_type} model...")
    
    training_results = trainer.train(
        model_type=model_type,
        X_train=X_train,
        y_train=y_train,
        X_val=X_test,  # Using test as validation for monitoring
        y_val=y_test,
        hyperparameters=best_params,
        cross_validate=cross_validate,
        cv_folds=5 if cross_validate else None
    )
    
    model = training_results['model']
    history = training_results['history']
    cv_scores = training_results.get('cv_scores', None)
    
    # Evaluate model
    logger.info("Evaluating model...")
    evaluator = ModelEvaluator(config)
    
    evaluation_results = evaluator.evaluate_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test
    )
    
    # Generate comprehensive report
    report = evaluator.generate_report(evaluation_results)
    
    # Save model and artifacts
    logger.info("Saving model and artifacts...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_name = f"{model_type}_{timestamp}"
    
    # Create model directory
    model_dir = os.path.join(output_dir, model_name)
    create_directory(model_dir)
    
    # Save model
    model_path = os.path.join(model_dir, 'model.pkl')
    if hasattr(model, 'save'):
        model.save(model_path)
    else:
        import pickle
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
    
    # Save training history
    history_path = os.path.join(model_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save evaluation results
    eval_path = os.path.join(model_dir, 'evaluation_results.json')
    with open(eval_path, 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    
    # Save report
    report_path = os.path.join(model_dir, 'model_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    
    # Save configuration
    config_path_out = os.path.join(model_dir, 'training_config.yaml')
    config_dict = {
        'model_type': model_type,
        'training_date': timestamp,
        'data_shape': {
            'train': X_train.shape,
            'test': X_test.shape
        },
        'hyperparameters': best_params,
        'cross_validation': cross_validate,
        'cv_scores': cv_scores
    }
    
    with open(config_path_out, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)
    
    # Generate and save plots
    plots_dir = os.path.join(model_dir, 'plots')
    create_directory(plots_dir)
    
    # Feature importance plot
    if hasattr(model, 'feature_importances_'):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        
        if hasattr(model, 'get_feature_importance'):
            importances = model.get_feature_importance()
        else:
            importances = model.feature_importances_
        
        feature_names = X_train.columns if hasattr(X_train, 'columns') else \
                       [f'feature_{i}' for i in range(X_train.shape[1])]
        
        indices = np.argsort(importances)[::-1][:20]  # Top 20 features
        
        plt.barh(range(len(indices)), importances[indices])
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.title('Top 20 Feature Importances')
        plt.tight_layout()
        
        importance_path = os.path.join(plots_dir, 'feature_importance.png')
        plt.savefig(importance_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # Prediction vs Actual plot
    plt.figure(figsize=(10, 8))
    
    # Training predictions
    train_pred = model.predict(X_train) if hasattr(model, 'predict') else None
    test_pred = model.predict(X_test) if hasattr(model, 'predict') else None
    
    if train_pred is not None and test_pred is not None:
        plt.subplot(2, 2, 1)
        plt.scatter(y_train, train_pred, alpha=0.5)
        plt.plot([y_train.min(), y_train.max()], 
                [y_train.min(), y_train.max()], 'r--', lw=2)
        plt.xlabel('Actual (Train)')
        plt.ylabel('Predicted (Train)')
        plt.title('Training Set: Predicted vs Actual')
        
        plt.subplot(2, 2, 2)
        plt.scatter(y_test, test_pred, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], 
                [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual (Test)')
        plt.ylabel('Predicted (Test)')
        plt.title('Test Set: Predicted vs Actual')
        
        # Residuals plot
        plt.subplot(2, 2, 3)
        train_residuals = y_train - train_pred.flatten() if train_pred.ndim > 1 else y_train - train_pred
        plt.scatter(train_pred, train_residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted (Train)')
        plt.ylabel('Residuals')
        plt.title('Training Set Residuals')
        
        plt.subplot(2, 2, 4)
        test_residuals = y_test - test_pred.flatten() if test_pred.ndim > 1 else y_test - test_pred
        plt.scatter(test_pred, test_residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted (Test)')
        plt.ylabel('Residuals')
        plt.title('Test Set Residuals')
        
        plt.tight_layout()
        pred_path = os.path.join(plots_dir, 'predictions_analysis.png')
        plt.savefig(pred_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # Learning curve (if available)
    if 'training_loss' in history and 'validation_loss' in history:
        plt.figure(figsize=(10, 6))
        
        train_loss = history['training_loss']
        val_loss = history['validation_loss']
        
        epochs = range(1, len(train_loss) + 1)
        plt.plot(epochs, train_loss, 'b-', label='Training Loss')
        plt.plot(epochs, val_loss, 'r-', label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.title('Learning Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        learning_path = os.path.join(plots_dir, 'learning_curve.png')
        plt.savefig(learning_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    logger.info(f"Model training completed. Artifacts saved to: {model_dir}")
    
    # Prepare return dictionary
    results = {
        'model': model,
        'model_path': model_path,
        'model_dir': model_dir,
        'training_results': training_results,
        'evaluation_results': evaluation_results,
        'report': report,
        'model_name': model_name,
        'timestamp': timestamp
    }
    
    return results


def compare_models(data_path: Optional[str] = None,
                   config_path: Optional[str] = None,
                   model_types: List[str] = None,
                   output_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Compare multiple models.
    
    Args:
        data_path: Path to processed data file
        config_path: Path to configuration file
        model_types: List of model types to compare
        output_dir: Output directory for comparison results
        
    Returns:
        Comparison results dictionary
    """
    if model_types is None:
        model_types = ['xgboost', 'random_forest', 'gradient_boosting']
    
    logger.info(f"Comparing models: {model_types}")
    
    comparison_results = {}
    
    for model_type in model_types:
        try:
            logger.info(f"\nTraining {model_type}...")
            results = train_model(
                data_path=data_path,
                config_path=config_path,
                model_type=model_type,
                output_dir=output_dir,
                tune_hyperparams=True,
                cross_validate=True
            )
            
            comparison_results[model_type] = {
                'metrics': results['evaluation_results']['test_metrics'],
                'model_path': results['model_path'],
                'training_time': results['training_results'].get('training_time', None)
            }
            
        except Exception as e:
            logger.error(f"Failed to train {model_type}: {e}")
            comparison_results[model_type] = {'error': str(e)}
    
    # Generate comparison report
    if output_dir:
        create_directory(output_dir)
        
        comparison_path = os.path.join(output_dir, 'model_comparison.json')
        with open(comparison_path, 'w') as f:
            json.dump(comparison_results, f, indent=2)
        
        # Create comparison table
        comparison_table = []
        for model_type, results in comparison_results.items():
            if 'metrics' in results:
                row = {
                    'Model': model_type,
                    'RMSE': results['metrics'].get('rmse', 'N/A'),
                    'MAE': results['metrics'].get('mae', 'N/A'),
                    'R2': results['metrics'].get('r2', 'N/A'),
                    'Training Time': results.get('training_time', 'N/A')
                }
                comparison_table.append(row)
        
        df_comparison = pd.DataFrame(comparison_table)
        
        # Save comparison table
        table_path = os.path.join(output_dir, 'model_comparison.csv')
        df_comparison.to_csv(table_path, index=False)
        
        logger.info(f"Model comparison saved to: {output_dir}")
    
    return comparison_results


def main():
    """Main function for standalone script execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train ML models')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to processed data file')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default='xgboost',
                       choices=['xgboost', 'random_forest', 'gradient_boosting',
                               'linear_regression', 'svm', 'neural_network',
                               'lstm', 'transformer', 'ensemble'],
                       help='Type of model to train')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory for model artifacts')
    parser.add_argument('--tune', action='store_true',
                       help='Perform hyperparameter tuning')
    parser.add_argument('--compare', action='store_true',
                       help='Compare multiple models')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['xgboost', 'random_forest', 'gradient_boosting'],
                       help='Models to compare (if --compare flag is used)')
    
    args = parser.parse_args()
    
    try:
        if args.compare:
            # Compare multiple models
            results = compare_models(
                data_path=args.data,
                config_path=args.config,
                model_types=args.models,
                output_dir=args.output
            )
            
            print("\nModel Comparison Results:")
            for model_type, model_results in results.items():
                print(f"\n{model_type}:")
                if 'metrics' in model_results:
                    for metric, value in model_results['metrics'].items():
                        print(f"  {metric}: {value:.4f}")
                elif 'error' in model_results:
                    print(f"  Error: {model_results['error']}")
                    
        else:
            # Train single model
            results = train_model(
                data_path=args.data,
                config_path=args.config,
                model_type=args.model,
                output_dir=args.output,
                tune_hyperparams=args.tune,
                cross_validate=True
            )
            
            print("\nTraining Results:")
            print(f"Model: {args.model}")
            print(f"Model saved to: {results['model_path']}")
            
            eval_results = results['evaluation_results']
            print("\nTest Metrics:")
            for metric, value in eval_results['test_metrics'].items():
                print(f"  {metric}: {value:.4f}")
            
            print(f"\nReport saved to: {results['model_dir']}/model_report.txt")
        
    except Exception as e:
        logger.error(f"Model training failed: {e}")
        raise


if __name__ == '__main__':
    main()
