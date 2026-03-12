"""
Tests for model implementations.
"""

import unittest
import numpy as np
import pandas as pd
import tempfile
import os
import torch
import warnings

from models import (
    BaseModel, 
    LSTMModel, 
    XGBoostModel, 
    TransformerModel, 
    EnsembleModel
)
from config import Config


class TestBaseModel(unittest.TestCase):
    """Test cases for BaseModel class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        # Create test data
        np.random.seed(self.config.RANDOM_SEED)
        self.X = np.random.randn(100, 10)
        self.y = np.random.randn(100)
        
        # Create sequence data for time series models
        self.X_seq = np.random.randn(100, 20, 5)  # (samples, timesteps, features)
        self.y_seq = np.random.randn(100, 1)
    
    def test_base_model_initialization(self):
        """Test BaseModel initialization."""
        model = BaseModel()
        
        # Check default attributes
        self.assertTrue(hasattr(model, 'is_fitted'))
        self.assertFalse(model.is_fitted)
        
        # Test with custom parameters
        model = BaseModel(name='test_model', version='1.0')
        self.assertEqual(model.name, 'test_model')
        self.assertEqual(model.version, '1.0')
    
    def test_base_model_abstract_methods(self):
        """Test that BaseModel raises NotImplementedError for abstract methods."""
        model = BaseModel()
        
        with self.assertRaises(NotImplementedError):
            model.predict(self.X)
        
        with self.assertRaises(NotImplementedError):
            model.save('test.pkl')
        
        with self.assertRaises(NotImplementedError):
            BaseModel.load('test.pkl')


class TestXGBoostModel(unittest.TestCase):
    """Test cases for XGBoostModel class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        np.random.seed(self.config.RANDOM_SEED)
        
        # Create test data
        n_samples = 100
        n_features = 10
        
        self.X_train = np.random.randn(n_samples, n_features)
        self.y_train = np.random.randn(n_samples)
        
        self.X_test = np.random.randn(20, n_features)
        self.y_test = np.random.randn(20)
    
    def test_xgboost_initialization(self):
        """Test XGBoostModel initialization."""
        # Test default initialization
        model = XGBoostModel()
        
        self.assertEqual(model.n_estimators, 100)
        self.assertEqual(model.max_depth, 6)
        self.assertEqual(model.learning_rate, 0.1)
        self.assertEqual(model.objective, 'reg:squarederror')
        
        # Test custom initialization
        model = XGBoostModel(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.05,
            objective='reg:absoluteerror'
        )
        
        self.assertEqual(model.n_estimators, 50)
        self.assertEqual(model.max_depth, 3)
        self.assertEqual(model.learning_rate, 0.05)
        self.assertEqual(model.objective, 'reg:absoluteerror')
    
    def test_xgboost_fit_predict(self):
        """Test XGBoostModel fit and predict methods."""
        model = XGBoostModel(n_estimators=10, random_state=42)
        
        # Fit model
        model.fit(self.X_train, self.y_train)
        
        # Check model is fitted
        self.assertTrue(model.is_fitted)
        self.assertIsNotNone(model.feature_importances_)
        
        # Make predictions
        predictions = model.predict(self.X_test)
        
        # Check predictions shape
        self.assertEqual(predictions.shape, (20,))
        
        # Check predictions are not all zeros
        self.assertFalse(np.all(predictions == 0))
    
    def test_xgboost_train_model(self):
        """Test XGBoostModel train_model method."""
        model = XGBoostModel(n_estimators=10, random_state=42)
        
        # Train model with validation
        results = model.train_model(
            X_train=self.X_train,
            y_train=self.y_train,
            X_val=self.X_test,
            y_val=self.y_test,
            early_stopping_rounds=5
        )
        
        # Check results structure
        self.assertIn('model', results)
        self.assertIn('training_loss', results)
        self.assertIn('validation_loss', results)
        self.assertIn('feature_importances', results)
        
        # Check model is fitted
        self.assertTrue(results['model'].is_fitted)
    
    def test_xgboost_save_load(self):
        """Test XGBoostModel save and load methods."""
        # Create and train model
        model = XGBoostModel(n_estimators=10, random_state=42)
        model.fit(self.X_train, self.y_train)
        
        # Save model
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
            model_path = tmp.name
        
        try:
            model.save(model_path)
            
            # Check file exists
            self.assertTrue(os.path.exists(model_path))
            
            # Load model
            loaded_model = XGBoostModel.load(model_path)
            
            # Check loaded model predictions match original
            original_pred = model.predict(self.X_test)
            loaded_pred = loaded_model.predict(self.X_test)
            
            np.testing.assert_array_almost_equal(original_pred, loaded_pred, decimal=5)
            
            # Check model configuration
            config = loaded_model.get_config()
            self.assertEqual(config['model_type'], 'XGBoost')
            self.assertEqual(config['n_estimators'], 10)
            
        finally:
            # Clean up
            if os.path.exists(model_path):
                os.remove(model_path)
    
    def test_xgboost_feature_importance(self):
        """Test XGBoostModel feature importance."""
        model = XGBoostModel(n_estimators=10, random_state=42)
        model.fit(self.X_train, self.y_train)
        
        # Get feature importances
        importances = model.get_feature_importance()
        
        # Check importances shape
        self.assertEqual(importances.shape, (self.X_train.shape[1],))
        
        # Check importances sum to 1
        self.assertAlmostEqual(importances.sum(), 1.0, places=5)
        
        # Check importances are non-negative
        self.assertTrue(np.all(importances >= 0))


class TestLSTMModel(unittest.TestCase):
    """Test cases for LSTMModel class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        np.random.seed(self.config.RANDOM_SEED)
        
        # Create sequence data for LSTM
        n_samples = 50
        sequence_length = 20
        n_features = 5
        
        self.X_seq = np.random.randn(n_samples, sequence_length, n_features)
        self.y_seq = np.random.randn(n_samples, 1)
        
        self.X_test_seq = np.random.randn(10, sequence_length, n_features)
    
    def test_lstm_initialization(self):
        """Test LSTMModel initialization."""
        # Test default initialization
        model = LSTMModel(
            input_size=5,
            hidden_size=64,
            num_layers=2,
            output_size=1
        )
        
        self.assertEqual(model.input_size, 5)
        self.assertEqual(model.hidden_size, 64)
        self.assertEqual(model.num_layers, 2)
        self.assertEqual(model.output_size, 1)
        self.assertTrue(model.attention)
        
        # Test custom initialization
        model = LSTMModel(
            input_size=10,
            hidden_size=128,
            num_layers=3,
            output_size=3,
            attention=False,
            bidirectional=True
        )
        
        self.assertEqual(model.input_size, 10)
        self.assertEqual(model.hidden_size, 128)
        self.assertEqual(model.num_layers, 3)
        self.assertEqual(model.output_size, 3)
        self.assertFalse(model.attention)
        self.assertTrue(model.bidirectional)
    
    def test_lstm_forward_pass(self):
        """Test LSTMModel forward pass."""
        model = LSTMModel(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=1,
            attention=True
        )
        
        # Create test tensor
        batch_size = 16
        sequence_length = 20
        input_size = 5
        
        X_tensor = torch.randn(batch_size, sequence_length, input_size)
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(X_tensor)
        
        # Check output shape
        self.assertEqual(output.shape, (batch_size, 1))
        
        # Check output values are finite
        self.assertTrue(torch.isfinite(output).all())
    
    def test_lstm_predict(self):
        """Test LSTMModel predict method."""
        model = LSTMModel(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            output_size=1
        )
        
        # Make predictions
        predictions = model.predict(self.X_seq)
        
        # Check predictions shape
        self.assertEqual(predictions.shape, (50, 1))
        
        # Check predictions are not all zeros
        self.assertFalse(np.all(predictions == 0))
    
    def test_lstm_save_load(self):
        """Test LSTMModel save and load methods."""
        # Create model
        model = LSTMModel(
            input_size=5,
            hidden_size=32,
            num_layers=2,
            output_size=1,
            attention=True
        )
        
        # Save model
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as tmp:
            model_path = tmp.name
        
        try:
            model.save(model_path)
            
            # Check file exists
            self.assertTrue(os.path.exists(model_path))
            
            # Load model
            loaded_model = LSTMModel.load(model_path)
            
            # Check model configuration
            self.assertEqual(loaded_model.input_size, 5)
            self.assertEqual(loaded_model.hidden_size, 32)
            self.assertEqual(loaded_model.num_layers, 2)
            self.assertEqual(loaded_model.output_size, 1)
            self.assertTrue(loaded_model.attention)
            
            # Check predictions match (within tolerance)
            original_pred = model.predict(self.X_test_seq)
            loaded_pred = loaded_model.predict(self.X_test_seq)
            
            np.testing.assert_array_almost_equal(
                original_pred, 
                loaded_pred, 
                decimal=5
            )
            
        finally:
            # Clean up
            if os.path.exists(model_path):
                os.remove(model_path)
    
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_lstm_gpu_support(self):
        """Test LSTMModel GPU support."""
        model = LSTMModel(
            input_size=5,
            hidden_size=32,
            num_layers=2,
            output_size=1
        )
        
        # Check model is on GPU if available
        if torch.cuda.is_available():
            self.assertEqual(str(model.device), 'cuda:0')
        else:
            self.assertEqual(str(model.device), 'cpu')


class TestTransformerModel(unittest.TestCase):
    """Test cases for TransformerModel class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        np.random.seed(self.config.RANDOM_SEED)
        
        # Create sequence data for Transformer
        n_samples = 50
        sequence_length = 20
        n_features = 8
        
        self.X_seq = np.random.randn(n_samples, sequence_length, n_features)
        self.y_seq = np.random.randn(n_samples, 1)
        
        self.X_test_seq = np.random.randn(10, sequence_length, n_features)
    
    def test_transformer_initialization(self):
        """Test TransformerModel initialization."""
        # Test default initialization
        model = TransformerModel(
            input_size=8,
            d_model=64,
            nhead=4,
            num_encoder_layers=3,
            output_size=1
        )
        
        self.assertEqual(model.input_size, 8)
        self.assertEqual(model.d_model, 64)
        self.assertEqual(model.nhead, 4)
        self.assertEqual(model.num_encoder_layers, 3)
        self.assertEqual(model.output_size, 1)
    
    def test_transformer_forward_pass(self):
        """Test TransformerModel forward pass."""
        model = TransformerModel(
            input_size=8,
            d_model=32,
            nhead=2,
            num_encoder_layers=2,
            output_size=1
        )
        
        # Create test tensor
        batch_size = 16
        sequence_length = 20
        input_size = 8
        
        X_tensor = torch.randn(batch_size, sequence_length, input_size)
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(X_tensor)
        
        # Check output shape
        self.assertEqual(output.shape, (batch_size, 1))
        
        # Check output values are finite
        self.assertTrue(torch.isfinite(output).all())
    
    def test_transformer_predict(self):
        """Test TransformerModel predict method."""
        model = TransformerModel(
            input_size=8,
            d_model=32,
            nhead=2,
            num_encoder_layers=2,
            output_size=1
        )
        
        # Make predictions
        predictions = model.predict(self.X_seq)
        
        # Check predictions shape
        self.assertEqual(predictions.shape, (50, 1))
        
        # Check predictions are not all zeros
        self.assertFalse(np.all(predictions == 0))
    
    def test_transformer_save_load(self):
        """Test TransformerModel save and load methods."""
        # Create model
        model = TransformerModel(
            input_size=8,
            d_model=32,
            nhead=2,
            num_encoder_layers=2,
            output_size=1
        )
        
        # Save model
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as tmp:
            model_path = tmp.name
        
        try:
            model.save(model_path)
            
            # Check file exists
            self.assertTrue(os.path.exists(model_path))
            
            # Load model
            loaded_model = TransformerModel.load(model_path)
            
            # Check model configuration
            self.assertEqual(loaded_model.input_size, 8)
            self.assertEqual(loaded_model.d_model, 32)
            self.assertEqual(loaded_model.nhead, 2)
            self.assertEqual(loaded_model.num_encoder_layers, 2)
            self.assertEqual(loaded_model.output_size, 1)
            
            # Check predictions match (within tolerance)
            original_pred = model.predict(self.X_test_seq)
            loaded_pred = loaded_model.predict(self.X_test_seq)
            
            np.testing.assert_array_almost_equal(
                original_pred, 
                loaded_pred, 
                decimal=5
            )
            
        finally:
            # Clean up
            if os.path.exists(model_path):
                os.remove(model_path)


class TestEnsembleModel(unittest.TestCase):
    """Test cases for EnsembleModel class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        np.random.seed(self.config.RANDOM_SEED)
        
        # Create test data
        n_samples = 100
        n_features = 10
        
        self.X_train = np.random.randn(n_samples, n_features)
        self.y_train = np.random.randn(n_samples)
        
        self.X_test = np.random.randn(20, n_features)
        self.y_test = np.random.randn(20)
        
        # Create base models
        self.base_models = [
            XGBoostModel(n_estimators=10, random_state=42),
            XGBoostModel(n_estimators=20, random_state=43),
            XGBoostModel(n_estimators=30, random_state=44)
        ]
    
    def test_ensemble_initialization(self):
        """Test EnsembleModel initialization."""
        # Test average ensemble
        ensemble = EnsembleModel(
            base_models=self.base_models,
            ensemble_method='average'
        )
        
        self.assertEqual(ensemble.ensemble_method, 'average')
        self.assertEqual(ensemble.n_base_models_, 3)
        self.assertIsNone(ensemble.weights)
        
        # Test weighted ensemble
        weights = [0.5, 0.3, 0.2]
        ensemble = EnsembleModel(
            base_models=self.base_models,
            ensemble_method='weighted',
            weights=weights
        )
        
        self.assertEqual(ensemble.ensemble_method, 'weighted')
        self.assertEqual(ensemble.weights, weights)
    
    def test_ensemble_fit_predict_average(self):
        """Test EnsembleModel fit and predict with averaging."""
        ensemble = EnsembleModel(
            base_models=self.base_models,
            ensemble_method='average'
        )
        
        # Fit ensemble
        ensemble.fit(self.X_train, self.y_train)
        
        # Check fitted
        self.assertTrue(ensemble.fitted_)
        
        # Make predictions
        predictions = ensemble.predict(self.X_test)
        
        # Check predictions shape
        self.assertEqual(predictions.shape, (20,))
        
        # Check predictions are average of base model predictions
        base_predictions = []
        for model in ensemble.base_models:
            base_predictions.append(model.predict(self.X_test))
        
        expected_average = np.mean(base_predictions, axis=0)
        np.testing.assert_array_almost_equal(predictions, expected_average, decimal=5)
    
    def test_ensemble_fit_predict_weighted(self):
        """Test EnsembleModel fit and predict with weighted averaging."""
        weights = [0.6, 0.3, 0.1]
        
        ensemble = EnsembleModel(
            base_models=self.base_models,
            ensemble_method='weighted',
            weights=weights
        )
        
        # Fit ensemble
        ensemble.fit(self.X_train, self.y_train)
        
        # Make predictions
        predictions = ensemble.predict(self.X_test)
        
        # Calculate weighted average manually
        base_predictions = []
        for model in ensemble.base_models:
            base_predictions.append(model.predict(self.X_test))
        
        weighted_sum = np.zeros_like(base_predictions[0])
        for i, pred in enumerate(base_predictions):
            weighted_sum += weights[i] * pred
        
        np.testing.assert_array_almost_equal(predictions, weighted_sum, decimal=5)
    
    def test_ensemble_fit_predict_stacking(self):
        """Test EnsembleModel fit and predict with stacking."""
        # Create meta model
        from sklearn.linear_model import LinearRegression
        meta_model = LinearRegression()
        
        # Create stacking ensemble
        ensemble = EnsembleModel(
            base_models=self.base_models,
            ensemble_method='stacking',
            meta_model=meta_model
        )
        
        # Fit ensemble
        ensemble.fit(self.X_train, self.y_train)
        
        # Make predictions
        predictions = ensemble.predict(self.X_test)
        
        # Check predictions shape
        self.assertEqual(predictions.shape, (20,))
        
        # Check meta model was fitted
        self.assertTrue(hasattr(meta_model, 'coef_'))
    
    def test_ensemble_save_load(self):
        """Test EnsembleModel save and load methods."""
        # Create and fit ensemble
        ensemble = EnsembleModel(
            base_models=self.base_models,
            ensemble_method='average'
        )
        ensemble.fit(self.X_train, self.y_train)
        
        # Save ensemble
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
            ensemble_path = tmp.name
        
        try:
            ensemble.save(ensemble_path)
            
            # Check file exists
            self.assertTrue(os.path.exists(ensemble_path))
            
            # Load ensemble
            loaded_ensemble = EnsembleModel.load(ensemble_path)
            
            # Check predictions match
            original_pred = ensemble.predict(self.X_test)
            loaded_pred = loaded_ensemble.predict(self.X_test)
            
            np.testing.assert_array_almost_equal(
                original_pred, 
                loaded_pred, 
                decimal=5
            )
            
            # Check ensemble configuration
            config = loaded_ensemble.get_config()
            self.assertEqual(config['model_type'], 'Ensemble')
            self.assertEqual(config['ensemble_method'], 'average')
            self.assertEqual(config['n_base_models'], 3)
            
        finally:
            # Clean up
            if os.path.exists(ensemble_path):
                os.remove(ensemble_path)
    
    def test_ensemble_get_base_model_predictions(self):
        """Test EnsembleModel get_base_model_predictions method."""
        ensemble = EnsembleModel(
            base_models=self.base_models,
            ensemble_method='average'
        )
        ensemble.fit(self.X_train, self.y_train)
        
        # Get base model predictions
        base_predictions = ensemble.get_base_model_predictions(self.X_test)
        
        # Check structure
        self.assertIsInstance(base_predictions, dict)
        self.assertEqual(len(base_predictions), 3)
        
        # Check each model's predictions
        for i, (model_name, predictions) in enumerate(base_predictions.items()):
            self.assertIn(f'model_{i+1}_XGBoostModel', model_name)
            self.assertEqual(predictions.shape, (20,))
            
            # Compare with direct model predictions
            direct_predictions = ensemble.base_models[i].predict(self.X_test)
            np.testing.assert_array_equal(predictions, direct_predictions)
    
    def test_ensemble_error_handling(self):
        """Test EnsembleModel error handling."""
        # Test invalid ensemble method
        with self.assertRaises(ValueError):
            EnsembleModel(
                base_models=self.base_models,
                ensemble_method='invalid_method'
            )
        
        # Test weighted ensemble without weights
        with self.assertRaises(ValueError):
            EnsembleModel(
                base_models=self.base_models,
                ensemble_method='weighted'
            )
        
        # Test stacking without meta model
        with self.assertRaises(ValueError):
            EnsembleModel(
                base_models=self.base_models,
                ensemble_method='stacking'
            )


if __name__ == '__main__':
    unittest.main()
