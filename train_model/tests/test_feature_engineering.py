"""
Tests for feature engineering functionality.
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from feature_engineering import FeatureEngineer
from config import Config


class TestFeatureEngineering(unittest.TestCase):
    """Test cases for FeatureEngineer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        self.engineer = FeatureEngineer(self.config)
        
        # Create comprehensive test data
        np.random.seed(self.config.RANDOM_SEED)
        n_samples = 200
        
        # Create time series data
        dates = pd.date_range('2023-01-01', periods=n_samples, freq='H')
        
        # Create features with different patterns
        trend = np.linspace(0, 10, n_samples)
        seasonality = 5 * np.sin(2 * np.pi * np.arange(n_samples) / 24)  # Daily seasonality
        noise = np.random.normal(0, 1, n_samples)
        
        self.test_data = pd.DataFrame({
            'timestamp': dates,
            'value': trend + seasonality + noise,
            'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
            'numeric1': np.random.normal(10, 2, n_samples),
            'numeric2': np.random.exponential(1, n_samples),
            'target': trend + np.random.normal(0, 0.5, n_samples)
        })
    
    def test_statistical_features(self):
        """Test statistical feature creation."""
        # Test rolling statistics
        window_sizes = [3, 7, 14]
        
        for window in window_sizes:
            # Create rolling features
            result = self.engineer.create_rolling_features(
                self.test_data.copy(),
                value_column='value',
                windows=[window]
            )
            
            # Check that rolling features are created
            self.assertIn(f'value_rolling_mean_{window}', result.columns)
            self.assertIn(f'value_rolling_std_{window}', result.columns)
            
            # Verify calculations
            rolling_mean = result[f'value_rolling_mean_{window}'].iloc[window-1]
            expected_mean = self.test_data['value'].iloc[:window].mean()
            self.assertAlmostEqual(rolling_mean, expected_mean, places=5)
    
    def test_time_features_comprehensive(self):
        """Test comprehensive time feature creation."""
        result = self.engineer.create_time_features(
            self.test_data.copy(),
            time_column='timestamp',
            extensive=True
        )
        
        # Check basic time features
        expected_features = ['hour', 'day', 'month', 'day_of_week', 'is_weekend']
        for feat in expected_features:
            self.assertIn(feat, result.columns)
        
        # Check derived time features
        self.assertIn('sin_hour', result.columns)
        self.assertIn('cos_hour', result.columns)
        
        # Check cyclic encoding
        hour_values = result['timestamp'].dt.hour
        expected_sin = np.sin(2 * np.pi * hour_values / 24)
        expected_cos = np.cos(2 * np.pi * hour_values / 24)
        
        np.testing.assert_array_almost_equal(
            result['sin_hour'].values,
            expected_sin.values,
            decimal=5
        )
        
        # Check weekend flag
        weekday_values = result['timestamp'].dt.dayofweek
        expected_weekend = (weekday_values >= 5).astype(int)
        np.testing.assert_array_equal(
            result['is_weekend'].values,
            expected_weekend.values
        )
    
    def test_lag_features_edge_cases(self):
        """Test lag feature creation with edge cases."""
        # Test with different lag configurations
        lag_sets = [
            [1, 2, 3],  # Small lags
            [1, 7, 30],  # Mixed lags
            list(range(1, 31))  # Many lags
        ]
        
        for lags in lag_sets:
            result = self.engineer.create_lag_features(
                self.test_data.copy(),
                value_column='value',
                lags=lags
            )
            
            # Check all lag features are created
            for lag in lags:
                lag_col = f'value_lag_{lag}'
                self.assertIn(lag_col, result.columns)
                
                # Check values match (for rows where lag exists)
                if lag < len(result):
                    self.assertEqual(
                        result[lag_col].iloc[lag],
                        self.test_data['value'].iloc[0]
                    )
    
    def test_interaction_features_multiple(self):
        """Test multiple interaction feature creation."""
        test_data = self.test_data.copy()
        
        # Create additional numeric columns
        test_data['num3'] = np.random.uniform(0, 1, len(test_data))
        test_data['num4'] = np.random.normal(5, 1, len(test_data))
        
        # Create interaction features
        result = self.engineer.create_interaction_features(
            test_data,
            columns=['numeric1', 'numeric2', 'num3', 'num4'],
            interaction_types=['product', 'ratio', 'difference']
        )
        
        # Check product interactions
        self.assertIn('numeric1_numeric2_product', result.columns)
        expected_product = test_data['numeric1'] * test_data['numeric2']
        np.testing.assert_array_almost_equal(
            result['numeric1_numeric2_product'].values,
            expected_product.values,
            decimal=5
        )
        
        # Check ratio interactions (if specified)
        if 'numeric1_numeric2_ratio' in result.columns:
            expected_ratio = test_data['numeric1'] / test_data['numeric2']
            np.testing.assert_array_almost_equal(
                result['numeric1_numeric2_ratio'].values,
                expected_ratio.values,
                decimal=5
            )
    
    def test_polynomial_features_high_degree(self):
        """Test polynomial feature creation with high degree."""
        test_data = self.test_data.copy()
        test_data['x'] = np.random.normal(0, 1, len(test_data))
        
        # Create polynomial features up to degree 3
        result = self.engineer.create_polynomial_features(
            test_data,
            columns=['x'],
            degree=3,
            interaction_only=False
        )
        
        # Check polynomial features
        expected_columns = ['x', 'x_2', 'x_3']
        for col in expected_columns:
            self.assertIn(col, result.columns)
        
        # Verify calculations
        np.testing.assert_array_almost_equal(
            result['x_2'].values,
            result['x'].values ** 2,
            decimal=5
        )
        
        np.testing.assert_array_almost_equal(
            result['x_3'].values,
            result['x'].values ** 3,
            decimal=5
        )
    
    def test_feature_selection(self):
        """Test feature selection methods."""
        # Create feature-rich data
        engineered_data = self.engineer.engineer_features(
            self.test_data.copy(),
            target_column='target',
            extensive=True
        )
        
        # Test correlation-based selection
        selected_corr = self.engineer.select_features_correlation(
            engineered_data,
            target_column='target',
            threshold=0.1
        )
        
        self.assertLessEqual(len(selected_corr), len(engineered_data.columns))
        self.assertIn('target', selected_corr.columns)
        
        # Test variance-based selection
        selected_var = self.engineer.select_features_variance(
            engineered_data.drop(columns=['target']),
            threshold=0.01
        )
        
        self.assertLessEqual(len(selected_var.columns), len(engineered_data.columns) - 1)
    
    def test_handle_categorical_features(self):
        """Test categorical feature handling."""
        test_data = self.test_data.copy()
        
        # Add more categorical columns
        test_data['cat2'] = np.random.choice(['X', 'Y', 'Z'], len(test_data))
        test_data['cat3'] = np.random.choice(['High', 'Medium', 'Low'], len(test_data))
        
        # Handle categorical features
        result = self.engineer.handle_categorical_features(
            test_data,
            categorical_columns=['category', 'cat2', 'cat3'],
            encoding_method='onehot'
        )
        
        # Check that categorical columns are encoded
        self.assertNotIn('category', result.columns)
        self.assertNotIn('cat2', result.columns)
        self.assertNotIn('cat3', result.columns)
        
        # Check one-hot encoding
        expected_prefixes = ['category_', 'cat2_', 'cat3_']
        has_encoded = any(col.startswith(prefix) for col in result.columns 
                         for prefix in expected_prefixes)
        self.assertTrue(has_encoded)
    
    def test_feature_scaling_methods(self):
        """Test different feature scaling methods."""
        test_data = self.test_data.copy()
        numeric_cols = ['value', 'numeric1', 'numeric2']
        
        # Test StandardScaler
        scaled_standard = self.engineer.scale_features(
            test_data[numeric_cols],
            method='standard'
        )
        
        for col in numeric_cols:
            self.assertAlmostEqual(scaled_standard[col].mean(), 0, delta=0.1)
            self.assertAlmostEqual(scaled_standard[col].std(), 1, delta=0.1)
        
        # Test MinMaxScaler
        scaled_minmax = self.engineer.scale_features(
            test_data[numeric_cols],
            method='minmax'
        )
        
        for col in numeric_cols:
            self.assertAlmostEqual(scaled_minmax[col].min(), 0, delta=0.1)
            self.assertAlmostEqual(scaled_minmax[col].max(), 1, delta=0.1)
        
        # Test RobustScaler
        scaled_robust = self.engineer.scale_features(
            test_data[numeric_cols],
            method='robust'
        )
        
        # RobustScaler should handle outliers better
        # Just check it doesn't crash and returns same shape
        self.assertEqual(scaled_robust.shape, test_data[numeric_cols].shape)
    
    def test_feature_engineering_pipeline(self):
        """Test the complete feature engineering pipeline."""
        # Run complete pipeline
        result = self.engineer.engineer_features(
            self.test_data.copy(),
            target_column='target',
            extensive=True,
            lag_windows=[1, 2, 3, 7],
            rolling_windows=[3, 7, 14],
            polynomial_degree=2
        )
        
        # Check results
        self.assertIsInstance(result, pd.DataFrame)
        self.assertGreater(len(result.columns), len(self.test_data.columns))
        
        # Check no missing values
        self.assertEqual(result.isna().sum().sum(), 0)
        
        # Check target column is preserved
        self.assertIn('target', result.columns)
        
        # Check data types
        for col in result.columns:
            if col != 'target':
                self.assertTrue(pd.api.types.is_numeric_dtype(result[col]))
    
    def test_error_handling(self):
        """Test error handling in feature engineering."""
        # Test with invalid column names
        with self.assertRaises(ValueError):
            self.engineer.create_lag_features(
                self.test_data.copy(),
                value_column='nonexistent_column',
                lags=[1, 2, 3]
            )
        
        # Test with empty data
        empty_data = pd.DataFrame()
        with self.assertRaises(ValueError):
            self.engineer.engineer_features(empty_data, target_column='target')
        
        # Test with invalid time column
        invalid_time_data = self.test_data.copy()
        invalid_time_data.rename(columns={'timestamp': 'not_timestamp'}, inplace=True)
        
        with self.assertRaises(ValueError):
            self.engineer.create_time_features(
                invalid_time_data,
                time_column='timestamp'
            )


if __name__ == '__main__':
    unittest.main()
