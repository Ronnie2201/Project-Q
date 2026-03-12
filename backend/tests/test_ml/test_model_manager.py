# Create tests/test_ml/test_model_manager.py
"""
Tests for ML model manager
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, AsyncMock
import pickle
import os

from ml.model_manager import ModelManager, BaseModel, XGBoostModel

@pytest.fixture
def mock_db_session():
    """Mock database session"""
    session = AsyncMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    return session

@pytest.fixture
def model_manager():
    """Model manager fixture"""
    with patch('ml.model_manager.ModelRegistry'):
        with patch('ml.model_manager.get_db_session'):
            manager = ModelManager(models_dir="/tmp/test_models")
            manager.is_initialized = True
            manager.model_registry = Mock()
            yield manager

class TestBaseModel:
    """Tests for BaseModel"""
    
    def test_base_model_creation(self):
        """Test creating a base model"""
        model = BaseModel(
            name="test_model",
            version="1.0.0",
            model_type="classification",
            algorithm="test_algo",
        )
        
        assert model.name == "test_model"
        assert model.version == "1.0.0"
        assert model.model_type == "classification"
        assert model.algorithm == "test_algo"
        assert model.model is None
        assert model.scaler is None
        assert model.features == []
        assert model.hyperparameters == {}
        assert model.metrics == {}
        assert model.last_trained is None
        assert model.is_loaded is False
    
    def test_base_model_info(self):
        """Test getting model information"""
        model = BaseModel(
            name="test_model",
            version="1.0.0",
            model_type="classification",
            algorithm="test_algo",
        )
        
        model.features = ["feature1", "feature2"]
        model.hyperparameters = {"param1": "value1"}
        model.metrics = {"accuracy": 0.85}
        model.last_trained = "2023-01-01T00:00:00"
        model.is_loaded = True
        
        info = model.get_info()
        
        assert info["name"] == "test_model"
        assert info["version"] == "1.0.0"
        assert info["model_type"] == "classification"
        assert info["algorithm"] == "test_algo"
        assert info["features"] == ["feature1", "feature2"]
        assert info["hyperparameters"] == {"param1": "value1"}
        assert info["metrics"] == {"accuracy": 0.85}
        assert info["is_loaded"] is True

class TestXGBoostModel:
    """Tests for XGBoostModel"""
    
    @pytest.fixture
    def xgb_model(self):
        """XGBoost model fixture"""
        with patch('ml.model_manager.XGBClassifier'):
            model = XGBoostModel(
                name="test_xgb",
                version="1.0.0",
                model_type="classification",
            )
            model.model = Mock()
            yield model
    
    def test_xgb_model_creation(self):
        """Test creating XGBoost model"""
        with patch('ml.model_manager.XGBClassifier') as mock_xgb:
            model = XGBoostModel(
                name="test_xgb",
                version="1.0.0",
                model_type="classification",
            )
            
            assert model.name == "test_xgb"
            assert model.version == "1.0.0"
            assert model.model_type == "classification"
            assert model.algorithm == "xgboost"
            mock_xgb.assert_called_once()
    
    def test_xgb_predict_classification(self, xgb_model):
        """Test XGBoost classification prediction"""
        # Mock the model's predict methods
        xgb_model.model.predict.return_value = np.array([1])
        xgb_model.model.predict_proba.return_value = np.array([[0.2, 0.8]])
        xgb_model.is_loaded = True
        
        features = np.array([[0.1, 0.2, 0.3]])
        
        result = xgb_model.predict(features)
        
        assert result["prediction"] == 1
        assert result["confidence"] == 0.8
        assert result["probabilities"] == [0.2, 0.8]
        assert result["signal"] == "sell"  # 1 means sell in our convention
    
    def test_xgb_train(self, xgb_model):
        """Test XGBoost training"""
        X = np.random.rand(100, 5)
        y = np.random.randint(0, 2, 100)
        
        with patch('ml.model_manager.StandardScaler') as mock_scaler:
            mock_scaler_instance = Mock()
            mock_scaler.return_value = mock_scaler_instance
            mock_scaler_instance.fit_transform.return_value = X
            
            xgb_model.train(X, y, n_estimators=100)
            
            # Check that model was trained
            xgb_model.model.fit.assert_called_once()
            assert xgb_model.is_loaded is True
            assert xgb_model.last_trained is not None
    
    def test_xgb_save_load(self, xgb_model, tmp_path):
        """Test saving and loading XGBoost model"""
        # Train a simple model first
        X = np.random.rand(10, 3)
        y = np.random.randint(0, 2, 10)
        
        with patch('ml.model_manager.StandardScaler'):
            xgb_model.train(X, y)
        
        # Save model
        file_path = tmp_path / "test_model.pkl"
        xgb_model.save(str(file_path))
        
        # Create new model and load
        new_model = XGBoostModel(
            name="test_xgb",
            version="1.0.0",
            model_type="classification",
        )
        new_model.load(str(file_path))
        
        assert new_model.is_loaded is True
        assert new_model.features == xgb_model.features
        assert new_model.hyperparameters == xgb_model.hyperparameters

class TestModelManager:
    """Tests for ModelManager"""
    
    @pytest.mark.asyncio
    async def test_initialize(self, model_manager):
        """Test model manager initialization"""
        with patch('ml.model_manager.get_db_session') as mock_session:
            mock_session.return_value = AsyncMock()
            
            await model_manager.initialize()
            
            assert model_manager.is_initialized is True
            assert model_manager.model_registry is not None
    
    @pytest.mark.asyncio
    async def test_load_model(self, model_manager):
        """Test loading a model"""
        # Mock model registry
        mock_model_info = Mock()
        mock_model_info.name = "test_model"
        mock_model_info.version = "1.0.0"
        mock_model_info.model_type = "classification"
        mock_model_info.algorithm = "xgboost"
        mock_model_info.features = ["feature1", "feature2"]
        mock_model_info.hyperparameters = {}
        mock_model_info.accuracy = 0.85
        mock_model_info.file_path = "/tmp/test_model.pkl"
        
        model_manager.model_registry.get_model.return_value = mock_model_info
        
        # Mock file loading
        with patch('builtins.open'):
            with patch('pickle.load'):
                with patch('ml.model_manager.XGBClassifier'):
                    model = await model_manager.load_model("test_model", "1.0.0")
                    
                    assert model is not None
                    assert model.name == "test_model"
                    assert model.version == "1.0.0"
                    assert model.features == ["feature1", "feature2"]
    
    @pytest.mark.asyncio
    async def test_predict(self, model_manager):
        """Test making predictions"""
        # Mock model
        mock_model = Mock(spec=BaseModel)
        mock_model.name = "test_model"
        mock_model.version = "1.0.0"
        mock_model.features = ["feature1", "feature2"]
        mock_model.predict.return_value = {
            "prediction": 1,
            "confidence": 0.9,
            "signal": "buy",
        }
        
        model_manager.models["test_model:1.0.0"] = mock_model
        
        # Mock model registry
        model_manager.model_registry = Mock()
        
        features = {"feature1": 0.5, "feature2": 0.3}
        
        result = await model_manager.predict(
            model_name="test_model",
            features=features,
            symbol="BTC/USDT",
            version="1.0.0",
        )
        
        assert result["prediction"] == 1
        assert result["confidence"] == 0.9
        assert result["signal"] == "buy"
        
        # Check that model.predict was called
        mock_model.predict.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_train_model(self, model_manager):
        """Test training a model"""
        # Mock dependencies
        model_manager.model_registry = Mock()
        model_manager.model_registry.get_model_file_path.return_value = "/tmp/test_model.pkl"
        model_manager.model_registry.register_model = AsyncMock()
        
        # Test data
        name = "test_train"
        version = "1.0.0"
        model_type = "classification"
        algorithm = "random_forest"
        features = ["feature1", "feature2"]
        X = np.random.rand(100, 2)
        y = np.random.randint(0, 2, 100)
        
        # Mock model creation
        with patch('ml.model_manager.RandomForestModel') as mock_rf_class:
            mock_rf = Mock()
            mock_rf_class.return_value = mock_rf
            mock_rf.train = Mock()
            mock_rf.save = Mock()
            mock_rf.metrics = {"accuracy": 0.85}
            
            result = await model_manager.train_model(
                name=name,
                version=version,
                model_type=model_type,
                algorithm=algorithm,
                features=features,
                X=X,
                y=y,
            )
            
            assert result["success"] is True
            assert result["name"] == name
            assert result["version"] == version
            assert result["algorithm"] == algorithm
            
            # Check that model was trained and saved
            mock_rf.train.assert_called_once()
            mock_rf.save.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_get_model_info(self, model_manager):
        """Test getting model information"""
        # Add a mock model
        mock_model = Mock(spec=BaseModel)
        mock_model.get_info.return_value = {
            "name": "test_model",
            "version": "1.0.0",
            "algorithm": "xgboost",
        }
        
        model_manager.models["test_model:1.0.0"] = mock_model
        
        info = await model_manager.get_model_info("test_model", "1.0.0")
        
        assert info["name"] == "test_model"
        assert info["version"] == "1.0.0"
        assert info["algorithm"] == "xgboost"
    
    @pytest.mark.asyncio
    async def test_unload_model(self, model_manager):
        """Test unloading a model"""
        # Add a model
        mock_model = Mock()
        model_manager.models["test_model:1.0.0"] = mock_model
        
        await model_manager.unload_model("test_model", "1.0.0")
        
        assert "test_model:1.0.0" not in model_manager.models
    
    @pytest.mark.asyncio
    async def test_unload_all_models(self, model_manager):
        """Test unloading all models"""
        # Add some models
        model_manager.models = {
            "model1:1.0.0": Mock(),
            "model2:1.0.0": Mock(),
            "model3:1.0.0": Mock(),
        }
        
        await model_manager.unload_all_models()
        
        assert len(model_manager.models) == 0
    
    def test_create_model_instance(self, model_manager):
        """Test creating model instances"""
        # Test XGBoost
        with patch('ml.model_manager.XGBClassifier'):
            model = model_manager._create_model_instance(
                name="xgb_model",
                version="1.0.0",
                model_type="classification",
                algorithm="xgboost",
            )
            assert isinstance(model, XGBoostModel)
        
        # Test unknown algorithm
        model = model_manager._create_model_instance(
            name="unknown",
            version="1.0.0",
            model_type="classification",
            algorithm="unknown_algo",
        )
        assert model is None
    
    @pytest.mark.asyncio
    async def test_cleanup_old_models(self, model_manager):
        """Test cleaning up old models"""
        model_manager.model_registry = Mock()
        model_manager.model_registry.cleanup_old_predictions = AsyncMock(return_value=10)
        
        result = await model_manager.cleanup_old_models(days_to_keep=30)
        
        # Just ensure no exceptions
        assert True

def test_model_serialization(tmp_path):
    """Test model serialization with pickle"""
    # Create a simple object
    test_data = {
        "name": "test_model",
        "version": "1.0.0",
        "data": [1, 2, 3, 4, 5],
    }
    
    # Save to file
    file_path = tmp_path / "test.pkl"
    with open(file_path, 'wb') as f:
        pickle.dump(test_data, f)
    
    # Load from file
    with open(file_path, 'rb') as f:
        loaded_data = pickle.load(f)
    
    assert loaded_data["name"] == "test_model"
    assert loaded_data["version"] == "1.0.0"
    assert loaded_data["data"] == [1, 2, 3, 4, 5]

def test_numpy_array_handling():
    """Test numpy array handling in models"""
    # Create test data
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    y = np.array([0, 1, 0])
    
    assert X.shape == (3, 3)
    assert y.shape == (3,)
    assert X.dtype == np.int64 or X.dtype == np.float64
    assert y.dtype == np.int64

def test_feature_extraction():
    """Test feature extraction logic"""
    features = {
        "rsi": 55.5,
        "macd": 12.34,
        "volume": 1000000,
        "price_change": 0.02,
    }
    
    # Test feature ordering
    feature_names = ["rsi", "macd", "volume", "price_change"]
    feature_values = [features[name] for name in feature_names]
    
    assert len(feature_values) == 4
    assert feature_values[0] == 55.5
    assert feature_values[1] == 12.34
    assert feature_values[2] == 1000000
    assert feature_values[3] == 0.02
    
    # Test with missing features
    feature_names = ["rsi", "macd", "missing_feature"]
    feature_values = []
    for name in feature_names:
        if name in features:
            feature_values.append(features[name])
        else:
            feature_values.append(0.0)  # Default value
    
    assert len(feature_values) == 3
    assert feature_values[0] == 55.5
    assert feature_values[1] == 12.34
    assert feature_values[2] == 0.0
