"""
Tests for model training functionality.
"""

import unittest
import numpy as np
import pandas as pd
import tempfile
import os
import json
import yaml
from datetime import datetime

from config import Config
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator
from hyperparameter_tuning import HyperparameterTuner
from models import XGBoostModel


class TestModelTrainer(unittest.TestCase):
    """Test cases for ModelTrainer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        # Create a temporary directory for test outputs
        self.test_dir = tempfile.mkdtemp()
        self.config.MODELS_DIR = os.path.join(self.test_dir, 'models')
        
        # Create directories
        os.makedirs(self.config.MODELS_DIR, exist_ok=True)
        
        # Initialize trainer
        self.trainer = ModelTrainer(self.config)
        
        # Create test data
        self.create_test_data()
    
    def create_test_data(self):
        """Create sample test data for training."""
        np.random.seed(self.config.RANDOM_SEED)
        
        n_samples = 200
        n_features = 10
        
        # Create features with some structure
        X = np.random.randn(n_samples, n_features)
        
        # Create target with linear relationship plus noise
        true_coef = np.random.randn(n_features)
        y = X @ true_coef + np.random.randn(n_samples) * 0.1
        
        # Add some categorical features
        categorical = np.random.choice(['A', 'B', 'C'], n_samples)
        
        self.test_data = pd.DataFrame(
            X,
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        self.test_data['category'] = categorical
        self.test_data['target'] = y
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.test_dir)
    
    def test_prepare_data(self):
        """Test data preparation for training."""
        # Prepare data
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(
            self.test_data,
            target_column='target',
            test_size=0.2
        )
        
        # Check shapes
        total_samples = len(self.test_data)
        expected_train = int(total_samples * 0.8)
        expected_test = total_samples - expected_train
        
        self.assertEqual(len(X_train), expected_train)
        self.assertEqual(len(X_test), expected_test)
        self.assertEqual(len(y_train), expected_train)
        self.assertEqual(len(y_test), expected_test)
        
        # Check target column is removed from features
        self.assertNotIn('target', X_train.columns)
        self.assertNotIn('target', X_test.columns)
        
        # Check categorical encoding
        if 'category' in X_train.columns:
            self.assertTrue(pd.api.types.is_numeric_dtype(X_train['category']))
    
    def test_train_xgboost(self):
        """Test XGBoost model training."""
        # Prepare data
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(
            self.test_data,
            target_column='target'
        )
        
        # Train XGBoost model
        results = self.trainer.train(
            model_type='xgboost',
            X_train=X_train,
            y_train=y_train,
            X_val=X_test,
            y_val=y_test,
            hyperparameters={'n_estimators': 10, 'max_depth': 3},
            cross_validate=False
        )
        
        # Check results structure
        self.assertIn('model', results)
        self.assertIn('history', results)
        self.assertIn('training_time', results)
        
        # Check model type
        model = results['model']
        self.assertIsInstance(model, XGBoostModel)
        
        # Check model is fitted
        self.assertTrue(model.is_fitted)
        
        # Check predictions
        predictions = model.predict(X_test)
        self.assertEqual(predictions.shape, y_test.shape)
    
    def test_train_with_cross_validation(self):
        """Test model training with cross-validation."""
        # Prepare data
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(
            self.test_data,
            target_column='target'
        )
        
        # Train with cross-validation
        results = self.trainer.train(
            model_type='xgboost',
            X_train=X_train,
            y_train=y_train,
            X_val=X_test,
            y_val=y_test,
            hyperparameters={'n_estimators': 10, 'max_depth': 3},
            cross_validate=True,
            cv_folds=3
        )
        
        # Check cross-validation results
        self.assertIn('cv_scores', results)
        self.assertIn('cv_mean', results['cv_scores'])
        self.assertIn('cv_std', results['cv_scores'])
        
        # Check scores are reasonable
        self.assertGreater(results['cv_scores']['cv_mean'], 0)
    
    def test_train_multiple_models(self):
        """Test training multiple model types."""
        model_types = ['xgboost', 'random_forest', 'gradient_boosting']
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(
            self.test_data,
            target_column='target',
            test_size=0.3
        )
        
        for model_type in model_types:
            with self.subTest(model_type=model_type):
                try:
                    results = self.trainer.train(
                        model_type=model_type,
                        X_train=X_train,
                        y_train=y_train,
                        X_val=X_test,
                        y_val=y_test,
                        hyperparameters={'n_estimators': 5},  # Small for quick testing
                        cross_validate=False
                    )
                    
                    # Basic checks
                    self.assertIn('model', results)
                    self.assertIsNotNone(results['model'])
                    
                    # Check model can make predictions
                    predictions = results['model'].predict(X_test)
                    self.assertEqual(predictions.shape, y_test.shape)
                    
                except Exception as e:
                    self.fail(f"Failed to train {model_type}: {e}")
    
    def test_save_load_model(self):
        """Test model saving and loading."""
        # Prepare data
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(
            self.test_data,
            target_column='target'
        )
        
        # Train model
        results = self.trainer.train(
            model_type='xgboost',
            X_train=X_train,
            y_train=y_train,
            X_val=X_test,
            y_val=y_test,
            hyperparameters={'n_estimators': 5}
        )
        
        model = results['model']
        
        # Save model
        model_path = os.path.join(self.test_dir, 'test_model.pkl')
        model.save(model_path)
        
        # Check file exists
        self.assertTrue(os.path.exists(model_path))
        
        # Load model
        loaded_model = XGBoostModel.load(model_path)
        
        # Check predictions match
        original_predictions = model.predict(X_test)
        loaded_predictions = loaded_model.predict(X_test)
        
        np.testing.assert_array_almost_equal(
            original_predictions,
            loaded_predictions,
            decimal=5
        )
    
    def test_training_history(self):
        """Test training history recording."""
        # Prepare data
        X_train, X_test, y_train, y_test = self.trainer.prepare_data(
            self.test_data,
            target_column='target'
        )
        
        # Train model
        results = self.trainer.train(
            model_type='xgboost',
            X_train=X_train,
            y_train=y_train,
            X_val=X_test,
            y_val=y_test,
            hyperparameters={'n_estimators': 10}
        )
        
        history = results['history']
        
        # Check history structure
        self.assertIn('training_loss', history)
        self.assertIn('validation_loss', history)
        self.assertIn('training_time', history)
        
        # Check losses are recorded
        self.assertGreater(len(history['training_loss']), 0)
        self.assertGreater(len(history['validation_loss']), 0)


class TestModelEvaluator(unittest.TestCase):
    """Test cases for ModelEvaluator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        # Create test data
        np.random.seed(self.config.RANDOM_SEED)
        
        n_samples = 100
        n_features = 5
        
        self.X_train = np.random.randn(n_samples, n_features)
        self.y_train = np.random.randn(n_samples)
        
        self.X_test = np.random.randn(20, n_features)
        self.y_test = np.random.randn(20)
        
        # Create a simple model
        from sklearn.linear_model import LinearRegression
        self.model = LinearRegression()
        self.model.fit(self.X_train, self.y_train)
        
        # Initialize evaluator
        self.evaluator = ModelEvaluator(self.config)
    
    def test_calculate_metrics(self):
        """Test metric calculation."""
        # Generate predictions
        y_pred = self.model.predict(self.X_test)
        
        # Calculate metrics
        metrics = self.evaluator.calculate_metrics(self.y_test, y_pred)
        
        # Check required metrics
        required_metrics = ['mse', 'rmse', 'mae', 'r2', 'mape']
        for metric in required_metrics:
            self.assertIn(metric, metrics)
            self.assertIsInstance(metrics[metric], float)
        
        # Check metric ranges
        self.assertGreaterEqual(metrics['r2'], -1)
        self.assertLessEqual(metrics['r2'], 1)
        self.assertGreaterEqual(metrics['mse'], 0)
        self.assertGreaterEqual(metrics['rmse'], 0)
        self.assertGreaterEqual(metrics['mae'], 0)
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        # Evaluate model
        results = self.evaluator.evaluate_model(
            model=self.model,
            X_train=self.X_train,
            y_train=self.y_train,
            X_test=self.X_test,
            y_test=self.y_test,
            detailed=True
        )
        
        # Check results structure
        required_keys = ['train_metrics', 'test_metrics', 'predictions', 'residuals']
        for key in required_keys:
            self.assertIn(key, results)
        
        # Check metrics
        self.assertIn('r2', results['train_metrics'])
        self.assertIn('r2', results['test_metrics'])
        
        # Check predictions shape
        self.assertEqual(results['predictions'].shape, self.y_test.shape)
        
        # Check residuals shape
        self.assertEqual(results['residuals'].shape, self.y_test.shape)
    
    def test_cross_validate(self):
        """Test cross-validation."""
        # Perform cross-validation
        cv_results = self.evaluator.cross_validate(
            model=self.model,
            X=self.X_train,
            y=self.y_train,
            cv_folds=3
        )
        
        # Check results structure
        self.assertIn('scores', cv_results)
        self.assertIn('mean_score', cv_results)
        self.assertIn('std_score', cv_results)
        
        # Check scores
        self.assertEqual(len(cv_results['scores']), 3)
        self.assertIsInstance(cv_results['mean_score'], float)
        self.assertIsInstance(cv_results['std_score'], float)
    
    def test_generate_report(self):
        """Test report generation."""
        # Evaluate model first
        results = self.evaluator.evaluate_model(
            model=self.model,
            X_train=self.X_train,
            y_train=self.y_train,
            X_test=self.X_test,
            y_test=self.y_test
        )
        
        # Generate report
        report = self.evaluator.generate_report(results)
        
        # Check report content
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 0)
        
        # Check report contains expected sections
        expected_sections = ['Model Evaluation Report', 'Training Metrics', 
                           'Test Metrics', 'Cross-Validation']
        for section in expected_sections:
            self.assertIn(section, report)
    
    def test_learning_curve(self):
        """Test learning curve generation."""
        # Generate learning curve
        learning_curve = self.evaluator.learning_curve(
            model=self.model,
            X=self.X_train,
            y=self.y_train,
            train_sizes=np.linspace(0.1, 1.0, 5)
        )
        
        # Check results structure
        self.assertIn('train_sizes', learning_curve)
        self.assertIn('train_scores', learning_curve)
        self.assertIn('val_scores', learning_curve)
        
        # Check array lengths
        self.assertEqual(len(learning_curve['train_sizes']), 5)
        self.assertEqual(len(learning_curve['train_scores']), 5)
        self.assertEqual(len(learning_curve['val_scores']), 5)
    
    def test_feature_importance_analysis(self):
        """Test feature importance analysis."""
        # Train a model with feature importance
        from sklearn.ensemble import RandomForestRegressor
        rf_model = RandomForestRegressor(n_estimators=10, random_state=42)
        rf_model.fit(self.X_train, self.y_train)
        
        # Analyze feature importance
        importance_results = self.evaluator.analyze_feature_importance(
            model=rf_model,
            feature_names=[f'feature_{i}' for i in range(self.X_train.shape[1])]
        )
        
        # Check results
        self.assertIn('importances', importance_results)
        self.assertIn('sorted_indices', importance_results)
        
        # Check importances shape
        self.assertEqual(len(importance_results['importances']), 
                        self.X_train.shape[1])


class TestHyperparameterTuner(unittest.TestCase):
    """Test cases for HyperparameterTuner class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        # Create test data
        np.random.seed(self.config.RANDOM_SEED)
        
        n_samples = 100
        n_features = 5
        
        self.X = np.random.randn(n_samples, n_features)
        self.y = np.random.randn(n_samples)
        
        # Initialize tuner
        self.tuner = HyperparameterTuner(self.config)
    
    def test_get_param_grid(self):
        """Test parameter grid generation."""
        # Test XGBoost parameter grid
        xgb_grid = self.tuner.get_param_grid('xgboost')
        
        self.assertIsInstance(xgb_grid, dict)
        self.assertIn('n_estimators', xgb_grid)
        self.assertIn('max_depth', xgb_grid)
        self.assertIn('learning_rate', xgb_grid)
        
        # Test Random Forest parameter grid
        rf_grid = self.tuner.get_param_grid('random_forest')
        
        self.assertIsInstance(rf_grid, dict)
        self.assertIn('n_estimators', rf_grid)
        self.assertIn('max_depth', rf_grid)
        
        # Test invalid model type
        with self.assertRaises(ValueError):
            self.tuner.get_param_grid('invalid_model')
    
    def test_grid_search(self):
        """Test grid search hyperparameter tuning."""
        # Perform grid search
        results = self.tuner.grid_search(
            model_type='xgboost',
            X=self.X,
            y=self.y,
            param_grid={
                'n_estimators': [5, 10],
                'max_depth': [3, 5]
            },
            cv_folds=2
        )
        
        # Check results structure
        self.assertIn('best_params', results)
        self.assertIn('best_score', results)
        self.assertIn('cv_results', results)
        
        # Check best parameters
        self.assertIn('n_estimators', results['best_params'])
        self.assertIn('max_depth', results['best_params'])
        
        # Check score is reasonable
        self.assertIsInstance(results['best_score'], float)
    
    def test_random_search(self):
        """Test random search hyperparameter tuning."""
        # Perform random search
        results = self.tuner.random_search(
            model_type='xgboost',
            X=self.X,
            y=self.y,
            param_distributions={
                'n_estimators': [5, 10, 15],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.3]
            },
            n_iter=4,
            cv_folds=2
        )
        
        # Check results structure
        self.assertIn('best_params', results)
        self.assertIn('best_score', results)
        self.assertIn('search_results', results)
        
        # Check number of iterations
        self.assertEqual(len(results['search_results']), 4)
    
    def test_bayesian_optimization(self):
        """Test Bayesian optimization hyperparameter tuning."""
        # Perform Bayesian optimization
        try:
            results = self.tuner.bayesian_optimization(
                model_type='xgboost',
                X=self.X,
                y=self.y,
                param_space={
                    'n_estimators': (5, 20),
                    'max_depth': (3, 10),
                    'learning_rate': (0.01, 0.3)
                },
                n_trials=5,
                cv_folds=2
            )
            
            # Check results structure
            self.assertIn('best_params', results)
            self.assertIn('best_score', results)
            self.assertIn('trials', results)
            
        except ImportError:
            # Optuna might not be installed
            self.skipTest("Optuna not installed, skipping Bayesian optimization test")
    
    def test_tune_hyperparameters(self):
        """Test main hyperparameter tuning method."""
        # Test grid search method
        results = self.tuner.tune_hyperparameters(
            model_type='xgboost',
            X=self.X,
            y=self.y,
            method='grid',
            cv_folds=2,
            n_trials=None
        )
        
        self.assertIn('best_params', results)
        self.assertIn('best_score', results)
        
        # Test random search method
        results = self.tuner.tune_hyperparameters(
            model_type='xgboost',
            X=self.X,
            y=self.y,
            method='random',
            cv_folds=2,
            n_trials=3
        )
        
        self.assertIn('best_params', results)
        self.assertIn('best_score', results)
    
    def test_create_study(self):
        """Test Optuna study creation for Bayesian optimization."""
        try:
            import optuna
            
            # Create study
            study = self.tuner.create_study(
                direction='minimize',
                study_name='test_study',
                storage=None
            )
            
            # Check study type
            self.assertIsInstance(study, optuna.study.Study)
            
        except ImportError:
            self.skipTest("Optuna not installed, skipping study creation test")
    
    def test_objective_function(self):
        """Test objective function for optimization."""
        try:
            import optuna
            
            # Create a trial
            study = optuna.create_study(direction='minimize')
            trial = study.ask()
            
            # Test objective function
            score = self.tuner._xgboost_objective(
                trial=trial,
                X=self.X,
                y=self.y,
                cv_folds=2
            )
            
            # Check score is a float
            self.assertIsInstance(score, float)
            
        except ImportError:
            self.skipTest("Optuna not installed, skipping objective function test")


if __name__ == '__main__':
    unittest.main()
