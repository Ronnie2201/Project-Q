"""
Tests for data pipeline functionality.
"""

import unittest
import pandas as pd
import numpy as np
import tempfile
import os
from datetime import datetime

from config import Config
from data_pipeline import DataPipeline
from feature_engineering import FeatureEngineer


class TestDataPipeline(unittest.TestCase):
    """Test cases for DataPipeline class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a temporary directory for test data
        self.test_dir = tempfile.mkdtemp()
        
        # Create a test configuration
        self.config = Config()
        self.config.RAW_DATA_DIR = os.path.join(self.test_dir, 'raw')
        self.config.PROCESSED_DATA_DIR = os.path.join(self.test_dir, 'processed')
        self.config.FEATURES_DIR = os.path.join(self.test_dir, 'features')
        self.config.RANDOM_SEED = 42
        
        # Create directories
        os.makedirs(self.config.RAW_DATA_DIR, exist_ok=True)
        os.makedirs(self.config.PROCESSED_DATA_DIR, exist_ok=True)
        os.makedirs(self.config.FEATURES_DIR, exist_ok=True)
        
        # Initialize pipeline
        self.pipeline = DataPipeline(self.config)
        
        # Create test data
        self.create_test_data()
    
    def create_test_data(self):
        """Create sample test data."""
        np.random.seed(self.config.RANDOM_SEED)
        
        # Create DataFrame with various data types and patterns
        n_samples = 100
        
        self.test_data = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
            'feature1': np.random.normal(0, 1, n_samples),
            'feature2': np.random.uniform(0, 10, n_samples),
            'feature3': np.random.choice(['A', 'B', 'C'], n_samples),
            'feature4': np.random.randint(0, 100, n_samples),
            'target': np.random.normal(0, 1, n_samples)
        })
        
        # Add some missing values
        self.test_data.loc[10:15, 'feature1'] = np.nan
        self.test_data.loc[20:25, 'feature2'] = np.nan
        
        # Add some outliers
        self.test_data.loc[30, 'feature1'] = 100  # Outlier
        self.test_data.loc[31, 'feature2'] = -100  # Outlier
        
        # Add some duplicate rows
        self.test_data = pd.concat([
            self.test_data,
            self.test_data.iloc[:5]  # Duplicate first 5 rows
        ], ignore_index=True)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.test_dir)
    
    def test_clean_data(self):
        """Test data cleaning functionality."""
        # Clean data
        cleaned_data = self.pipeline.clean_data(self.test_data.copy())
        
        # Check duplicates removed
        original_rows = len(self.test_data)
        cleaned_rows = len(cleaned_data)
        self.assertLess(cleaned_rows, original_rows)
        
        # Check column names are cleaned
        for col in cleaned_data.columns:
            self.assertFalse(' ' in col)  # No spaces in column names
    
    def test_handle_missing_values(self):
        """Test missing value handling."""
        # Count missing values before
        missing_before = self.test_data.isna().sum().sum()
        self.assertGreater(missing_before, 0)
        
        # Handle missing values
        filled_data = self.pipeline.handle_missing_values(self.test_data.copy())
        
        # Check missing values after
        missing_after = filled_data.isna().sum().sum()
        self.assertEqual(missing_after, 0)
        
        # Check that numeric columns are filled
        self.assertFalse(filled_data['feature1'].isna().any())
        self.assertFalse(filled_data['feature2'].isna().any())
    
    def test_remove_outliers(self):
        """Test outlier removal."""
        # Remove outliers
        cleaned_data = self.pipeline.remove_outliers(self.test_data.copy())
        
        # Check that extreme values are removed
        self.assertLess(cleaned_data['feature1'].max(), 50)
        self.assertGreater(cleaned_data['feature2'].min(), -50)
    
    def test_encode_categorical(self):
        """Test categorical encoding."""
        # Encode categorical data
        encoded_data = self.pipeline.encode_categorical(self.test_data.copy())
        
        # Check that categorical column is encoded
        self.assertIn('feature3', encoded_data.columns)
        
        # Check that encoded columns are numeric
        self.assertTrue(pd.api.types.is_numeric_dtype(encoded_data['feature3']))
    
    def test_scale_features(self):
        """Test feature scaling."""
        # Scale features
        scaled_data = self.pipeline.scale_features(self.test_data.copy())
        
        # Check that numeric columns are scaled
        numeric_cols = ['feature1', 'feature2', 'feature4']
        for col in numeric_cols:
            if col in scaled_data.columns:
                # Check mean is close to 0 and std close to 1
                mean_val = scaled_data[col].mean()
                std_val = scaled_data[col].std()
                
                self.assertAlmostEqual(mean_val, 0, delta=0.1)
                self.assertAlmostEqual(std_val, 1, delta=0.1)
    
    def test_basic_feature_engineering(self):
        """Test basic feature engineering."""
        # Apply feature engineering
        engineered_data = self.pipeline.basic_feature_engineering(self.test_data.copy())
        
        # Check that new features are created
        original_cols = set(self.test_data.columns)
        new_cols = set(engineered_data.columns)
        
        self.assertTrue(len(new_cols) > len(original_cols))
        
        # Check specific engineered features
        if 'timestamp' in engineered_data.columns:
            self.assertIn('hour', engineered_data.columns)
            self.assertIn('day_of_week', engineered_data.columns)
    
    def test_full_pipeline(self):
        """Test the full data pipeline."""
        # Apply all steps
        processed_data = self.pipeline.process_data(self.test_data.copy())
        
        # Check data shape
        self.assertIsInstance(processed_data, pd.DataFrame)
        self.assertGreater(len(processed_data), 0)
        
        # Check no missing values
        self.assertEqual(processed_data.isna().sum().sum(), 0)
        
        # Check all numeric (except possibly timestamp)
        numeric_cols = processed_data.select_dtypes(include=[np.number]).columns
        self.assertGreater(len(numeric_cols), 0)


class TestFeatureEngineer(unittest.TestCase):
    """Test cases for FeatureEngineer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = Config()
        self.config.RANDOM_SEED = 42
        
        self.engineer = FeatureEngineer(self.config)
        
        # Create test data
        np.random.seed(self.config.RANDOM_SEED)
        n_samples = 100
        
        self.test_data = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=n_samples, freq='H'),
            'value': np.random.normal(0, 1, n_samples),
            'category': np.random.choice(['A', 'B', 'C'], n_samples),
            'target': np.random.normal(0, 1, n_samples)
        })
    
    def test_create_time_features(self):
        """Test time-based feature creation."""
        features = self.engineer.create_time_features(
            self.test_data.copy(),
            time_column='timestamp'
        )
        
        # Check time features are created
        expected_features = ['hour', 'day', 'month', 'day_of_week']
        for feat in expected_features:
            self.assertIn(feat, features.columns)
        
        # Check values are in expected ranges
        self.assertTrue(all(0 <= features['hour'] <= 23))
        self.assertTrue(all(1 <= features['day'] <= 31))
        self.assertTrue(all(1 <= features['month'] <= 12))
        self.assertTrue(all(0 <= features['day_of_week'] <= 6))
    
    def test_create_lag_features(self):
        """Test lag feature creation."""
        features = self.engineer.create_lag_features(
            self.test_data.copy(),
            value_column='value',
            lags=[1, 2, 3, 7]
        )
        
        # Check lag features are created
        for lag in [1, 2, 3, 7]:
            lag_col = f'value_lag_{lag}'
            self.assertIn(lag_col, features.columns)
        
        # Check lag values
        self.assertTrue(features['value_lag_1'].iloc[1] == self.test_data['value'].iloc[0])
    
    def test_create_rolling_features(self):
        """Test rolling window feature creation."""
        features = self.engineer.create_rolling_features(
            self.test_data.copy(),
            value_column='value',
            windows=[3, 7, 14]
        )
        
        # Check rolling features are created
        for window in [3, 7, 14]:
            mean_col = f'value_rolling_mean_{window}'
            std_col = f'value_rolling_std_{window}'
            
            self.assertIn(mean_col, features.columns)
            self.assertIn(std_col, features.columns)
        
        # Check rolling calculations
        rolling_mean_3 = features['value_rolling_mean_3'].iloc[10]
        expected_mean = self.test_data['value'].iloc[8:11].mean()
        self.assertAlmostEqual(rolling_mean_3, expected_mean, places=5)
    
    def test_create_interaction_features(self):
        """Test interaction feature creation."""
        # Need numeric columns for interaction
        test_data = self.test_data.copy()
        test_data['numeric1'] = np.random.normal(0, 1, len(test_data))
        test_data['numeric2'] = np.random.normal(0, 1, len(test_data))
        
        features = self.engineer.create_interaction_features(
            test_data,
            columns=['numeric1', 'numeric2']
        )
        
        # Check interaction feature is created
        self.assertIn('numeric1_numeric2', features.columns)
        
        # Check interaction calculation
        expected_interaction = test_data['numeric1'] * test_data['numeric2']
        pd.testing.assert_series_equal(
            features['numeric1_numeric2'],
            expected_interaction,
            check_names=False
        )
    
    def test_create_polynomial_features(self):
        """Test polynomial feature creation."""
        test_data = self.test_data.copy()
        test_data['x'] = np.random.normal(0, 1, len(test_data))
        
        features = self.engineer.create_polynomial_features(
            test_data,
            columns=['x'],
            degree=2
        )
        
        # Check polynomial features are created
        self.assertIn('x', features.columns)
        self.assertIn('x_2', features.columns)
        
        # Check polynomial calculation
        self.assertTrue(all(features['x_2'] == features['x'] ** 2))
    
    def test_engineer_features_full(self):
        """Test full feature engineering pipeline."""
        features = self.engineer.engineer_features(
            self.test_data.copy(),
            target_column='target'
        )
        
        # Check that features are created
        self.assertIsInstance(features, pd.DataFrame)
        self.assertGreater(len(features.columns), len(self.test_data.columns))
        
        # Check no missing values in new features
        new_cols = set(features.columns) - set(self.test_data.columns)
        for col in new_cols:
            self.assertEqual(features[col].isna().sum(), 0)


if __name__ == '__main__':
    unittest.main()
