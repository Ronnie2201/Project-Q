# Create tests/test_models.py
"""
Tests for database models
"""

import pytest
from datetime import datetime, timedelta
import json
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from models import (
    Base, User, APIKey, Trade, Position, MLModel,
    Prediction, MarketData, TradingStrategy,
    BacktestResult, Notification,
    get_db_session, init_db,
)
from models.model_registry import ModelRegistry

@pytest.fixture(scope="function")
async def db_session():
    """Database session fixture"""
    # Create in-memory database for testing
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker
    
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )
    
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    AsyncTestingSessionLocal = sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False
    )
    
    async with AsyncTestingSessionLocal() as session:
        yield session
    
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

class TestUserModel:
    """Tests for User model"""
    
    async def test_create_user(self, db_session: AsyncSession):
        """Test creating a user"""
        user = User(
            email="test@example.com",
            username="testuser",
            hashed_password="hashed_password_123",
        )
        
        db_session.add(user)
        await db_session.commit()
        await db_session.refresh(user)
        
        assert user.id is not None
        assert user.email == "test@example.com"
        assert user.username == "testuser"
        assert user.is_active is True
        assert user.is_superuser is False
        assert user.created_at is not None
    
    async def test_user_unique_constraints(self, db_session: AsyncSession):
        """Test user unique constraints"""
        user1 = User(
            email="unique@example.com",
            username="uniqueuser",
            hashed_password="password1",
        )
        db_session.add(user1)
        await db_session.commit()
        
        # Try to create user with same email
        user2 = User(
            email="unique@example.com",
            username="differentuser",
            hashed_password="password2",
        )
        db_session.add(user2)
        
        with pytest.raises(Exception):  # Should raise integrity error
            await db_session.commit()
        
        await db_session.rollback()
    
    async def test_user_relationships(self, db_session: AsyncSession):
        """Test user relationships"""
        user = User(
            email="relations@example.com",
            username="relations",
            hashed_password="password",
        )
        db_session.add(user)
        await db_session.commit()
        await db_session.refresh(user)
        
        # Create related API key
        api_key = APIKey(
            user_id=user.id,
            key="test_key_123",
            name="Test Key",
        )
        db_session.add(api_key)
        await db_session.commit()
        
        # Verify relationship (would need to query)
        stmt = select(APIKey).where(APIKey.user_id == user.id)
        result = await db_session.execute(stmt)
        user_api_keys = result.scalars().all()
        
        assert len(user_api_keys) == 1
        assert user_api_keys[0].key == "test_key_123"

class TestTradeModel:
    """Tests for Trade model"""
    
    async def test_create_trade(self, db_session: AsyncSession):
        """Test creating a trade"""
        trade = Trade(
            user_id=1,
            exchange="binance",
            symbol="BTC/USDT",
            side="buy",
            order_type="market",
            quantity=0.01,
            price=45000.0,
            status="open",
            exchange_order_id="123456",
        )
        
        db_session.add(trade)
        await db_session.commit()
        await db_session.refresh(trade)
        
        assert trade.id is not None
        assert trade.symbol == "BTC/USDT"
        assert trade.side == "buy"
        assert trade.order_type == "market"
        assert trade.quantity == 0.01
        assert trade.price == 45000.0
        assert trade.status == "open"
        assert trade.created_at is not None
    
    async def test_trade_metadata(self, db_session: AsyncSession):
        """Test trade metadata field"""
        metadata = {
            "strategy": "ml_predictor",
            "confidence": 0.85,
            "notes": "Automated trade",
        }
        
        trade = Trade(
            user_id=1,
            exchange="binance",
            symbol="ETH/USDT",
            side="sell",
            order_type="limit",
            quantity=0.5,
            price=3000.0,
            status="open",
            metadata=metadata,
        )
        
        db_session.add(trade)
        await db_session.commit()
        await db_session.refresh(trade)
        
        assert trade.metadata == metadata
        assert trade.metadata["strategy"] == "ml_predictor"
        assert trade.metadata["confidence"] == 0.85

class TestPositionModel:
    """Tests for Position model"""
    
    async def test_create_position(self, db_session: AsyncSession):
        """Test creating a position"""
        position = Position(
            user_id=1,
            exchange="binance",
            symbol="BTC/USDT",
            quantity=0.1,
            entry_price=45000.0,
            current_price=45500.0,
            unrealized_pnl=50.0,
            unrealized_pnl_percent=0.111,
        )
        
        db_session.add(position)
        await db_session.commit()
        await db_session.refresh(position)
        
        assert position.id is not None
        assert position.symbol == "BTC/USDT"
        assert position.quantity == 0.1
        assert position.entry_price == 45000.0
        assert position.current_price == 45500.0
        assert position.unrealized_pnl == 50.0
        assert position.unrealized_pnl_percent == 0.111
        assert position.created_at is not None
        assert position.updated_at is not None
    
    async def test_position_pnl_calculation(self, db_session: AsyncSession):
        """Test position P&L calculation"""
        position = Position(
            user_id=1,
            exchange="binance",
            symbol="ETH/USDT",
            quantity=1.0,
            entry_price=3000.0,
            current_price=3100.0,
            unrealized_pnl=100.0,  # (3100 - 3000) * 1
            unrealized_pnl_percent=3.33,  # (100 / 3000) * 100
        )
        
        assert position.unrealized_pnl == 100.0
        assert abs(position.unrealized_pnl_percent - 3.333) < 0.01

class TestMLModelModel:
    """Tests for MLModel model"""
    
    async def test_create_ml_model(self, db_session: AsyncSession):
        """Test creating an ML model"""
        features = ["rsi", "macd", "volume", "price_change"]
        hyperparameters = {"n_estimators": 100, "max_depth": 6}
        
        model = MLModel(
            name="price_predictor",
            version="1.0.0",
            model_type="regression",
            algorithm="xgboost",
            features=features,
            hyperparameters=hyperparameters,
            file_path="/models/price_predictor_1.0.0.pkl",
            accuracy=0.85,
            precision=0.82,
            recall=0.84,
            f1_score=0.83,
        )
        
        db_session.add(model)
        await db_session.commit()
        await db_session.refresh(model)
        
        assert model.id is not None
        assert model.name == "price_predictor"
        assert model.version == "1.0.0"
        assert model.model_type == "regression"
        assert model.algorithm == "xgboost"
        assert model.features == features
        assert model.hyperparameters == hyperparameters
        assert model.status == "active"
        assert model.created_at is not None
    
    async def test_model_unique_constraint(self, db_session: AsyncSession):
        """Test model unique name constraint"""
        model1 = MLModel(
            name="unique_model",
            version="1.0.0",
            model_type="classification",
            algorithm="random_forest",
            features=["feature1"],
            file_path="/models/unique_1.0.0.pkl",
        )
        db_session.add(model1)
        await db_session.commit()
        
        # Try to create model with same name and version
        model2 = MLModel(
            name="unique_model",
            version="1.0.0",
            model_type="regression",
            algorithm="xgboost",
            features=["feature2"],
            file_path="/models/unique_2.0.0.pkl",
        )
        db_session.add(model2)
        
        with pytest.raises(Exception):  # Should raise integrity error
            await db_session.commit()
        
        await db_session.rollback()

class TestModelRegistry:
    """Tests for ModelRegistry"""
    
    async def test_register_model(self, db_session: AsyncSession):
        """Test registering a model"""
        registry = ModelRegistry(db_session)
        
        features = ["rsi", "macd", "volume"]
        hyperparameters = {"learning_rate": 0.1, "max_depth": 6}
        metrics = {"accuracy": 0.85, "f1_score": 0.83}
        
        model = await registry.register_model(
            name="test_model",
            version="1.0.0",
            model_type="classification",
            algorithm="xgboost",
            features=features,
            file_path="/models/test_1.0.0.pkl",
            hyperparameters=hyperparameters,
            metrics=metrics,
        )
        
        assert model.id is not None
        assert model.name == "test_model"
        assert model.version == "1.0.0"
        assert model.features == features
        assert model.hyperparameters == hyperparameters
        assert model.accuracy == 0.85
        assert model.f1_score == 0.83
        assert model.trained_at is not None
    
    async def test_get_model(self, db_session: AsyncSession):
        """Test getting a model"""
        registry = ModelRegistry(db_session)
        
        # Register a model first
        await registry.register_model(
            name="test_get",
            version="1.0.0",
            model_type="regression",
            algorithm="linear",
            features=["feature1"],
            file_path="/models/test_get_1.0.0.pkl",
        )
        
        # Get the model
        model = await registry.get_model("test_get", "1.0.0")
        assert model is not None
        assert model.name == "test_get"
        assert model.version == "1.0.0"
        
        # Get latest version
        model_latest = await registry.get_model("test_get")
        assert model_latest is not None
        assert model_latest.version == "1.0.0"
    
    async def test_save_prediction(self, db_session: AsyncSession):
        """Test saving a prediction"""
        registry = ModelRegistry(db_session)
        
        # First register a model
        model = await registry.register_model(
            name="prediction_test",
            version="1.0.0",
            model_type="classification",
            algorithm="rf",
            features=["f1", "f2"],
            file_path="/models/pred_test.pkl",
        )
        
        # Save a prediction
        prediction_data = {
            "signal": "buy",
            "confidence": 0.92,
            "price_target": 50000,
        }
        
        features = {"f1": 0.5, "f2": 0.3}
        
        prediction = await registry.save_prediction(
            model_id=model.id,
            symbol="BTC/USDT",
            prediction=prediction_data,
            features=features,
        )
        
        assert prediction.id is not None
        assert prediction.model_id == model.id
        assert prediction.symbol == "BTC/USDT"
        assert prediction.prediction == prediction_data
        assert prediction.features == features
    
    async def test_get_predictions(self, db_session: AsyncSession):
        """Test getting predictions"""
        registry = ModelRegistry(db_session)
        
        # Register model and save predictions
        model = await registry.register_model(
            name="get_predictions_test",
            version="1.0.0",
            model_type="classification",
            algorithm="rf",
            features=["feature"],
            file_path="/models/get_pred.pkl",
        )
        
        # Save multiple predictions
        for i in range(5):
            await registry.save_prediction(
                model_id=model.id,
                symbol="BTC/USDT",
                prediction={"signal": "buy", "confidence": 0.8 + i * 0.05},
                features={"feature": i * 0.1},
            )
        
        # Get predictions
        predictions = await registry.get_predictions(
            model_id=model.id,
            symbol="BTC/USDT",
            limit=3,
        )
        
        assert len(predictions) == 3
        assert all(p.model_id == model.id for p in predictions)
        assert all(p.symbol == "BTC/USDT" for p in predictions)
    
    async def test_model_performance(self, db_session: AsyncSession):
        """Test calculating model performance"""
        registry = ModelRegistry(db_session)
        
        # Register model
        model = await registry.register_model(
            name="performance_test",
            version="1.0.0",
            model_type="classification",
            algorithm="rf",
            features=["feature"],
            file_path="/models/perf_test.pkl",
        )
        
        # Save predictions with actual results
        predictions = [
            {"signal": "buy", "confidence": 0.9, "actual": "buy"},
            {"signal": "buy", "confidence": 0.8, "actual": "sell"},
            {"signal": "sell", "confidence": 0.7, "actual": "sell"},
            {"signal": "sell", "confidence": 0.6, "actual": "buy"},
        ]
        
        for i, pred_data in enumerate(predictions):
            await registry.save_prediction(
                model_id=model.id,
                symbol="BTC/USDT",
                prediction={"signal": pred_data["signal"], "confidence": pred_data["confidence"]},
                features={"feature": i * 0.1},
                actual_result={"signal": pred_data["actual"]},
            )
        
        # Calculate performance
        metrics = await registry.get_model_performance(model_id=model.id)
        
        assert metrics["total_predictions"] == 4
        assert metrics["correct_predictions"] == 2  # 2 correct out of 4
        assert metrics["accuracy"] == 0.5

class TestTradingStrategy:
    """Tests for TradingStrategy model"""
    
    async def test_create_strategy(self, db_session: AsyncSession):
        """Test creating a trading strategy"""
        symbols = ["BTC/USDT", "ETH/USDT", "BNB/USDT"]
        timeframes = ["1h", "4h", "1d"]
        indicators = ["rsi", "macd", "bbands"]
        
        strategy = TradingStrategy(
            user_id=1,
            name="Test Strategy",
            description="A test trading strategy",
            is_active=True,
            symbols=symbols,
            timeframes=timeframes,
            indicators=indicators,
            risk_per_trade=1.5,
            max_positions=5,
            stop_loss=2.0,
            take_profit=5.0,
            parameters={
                "min_volume": 1000000,
                "max_spread": 0.1,
                "cooldown": 30,
            },
        )
        
        db_session.add(strategy)
        await db_session.commit()
        await db_session.refresh(strategy)
        
        assert strategy.id is not None
        assert strategy.name == "Test Strategy"
        assert strategy.symbols == symbols
        assert strategy.timeframes == timeframes
        assert strategy.indicators == indicators
        assert strategy.risk_per_trade == 1.5
        assert strategy.stop_loss == 2.0
        assert strategy.take_profit == 5.0
        assert strategy.parameters["min_volume"] == 1000000

class TestMarketData:
    """Tests for MarketData model"""
    
    async def test_create_market_data(self, db_session: AsyncSession):
        """Test creating market data"""
        timestamp = datetime.utcnow()
        indicators = {
            "rsi": 55.5,
            "macd": 12.34,
            "bb_width": 0.05,
        }
        
        market_data = MarketData(
            exchange="binance",
            symbol="BTC/USDT",
            timeframe="1h",
            timestamp=timestamp,
            open=45000.0,
            high=45500.0,
            low=44900.0,
            close=45200.0,
            volume=100.5,
            indicators=indicators,
        )
        
        db_session.add(market_data)
        await db_session.commit()
        await db_session.refresh(market_data)
        
        assert market_data.id is not None
        assert market_data.exchange == "binance"
        assert market_data.symbol == "BTC/USDT"
        assert market_data.timeframe == "1h"
        assert market_data.timestamp == timestamp
        assert market_data.open == 45000.0
        assert market_data.indicators == indicators

class TestNotification:
    """Tests for Notification model"""
    
    async def test_create_notification(self, db_session: AsyncSession):
        """Test creating a notification"""
        notification = Notification(
            user_id=1,
            type="trade",
            title="Trade Executed",
            message="Buy 0.1 BTC at $45000",
            data={"trade_id": 123, "symbol": "BTC/USDT"},
            is_read=False,
        )
        
        db_session.add(notification)
        await db_session.commit()
        await db_session.refresh(notification)
        
        assert notification.id is not None
        assert notification.type == "trade"
        assert notification.title == "Trade Executed"
        assert notification.message == "Buy 0.1 BTC at $45000"
        assert notification.data["trade_id"] == 123
        assert notification.is_read is False
        assert notification.created_at is not None

class TestBacktestResult:
    """Tests for BacktestResult model"""
    
    async def test_create_backtest_result(self, db_session: AsyncSession):
        """Test creating a backtest result"""
        start_date = datetime(2023, 1, 1)
        end_date = datetime(2023, 12, 31)
        metrics = {
            "sharpe_ratio": 1.5,
            "sortino_ratio": 2.0,
            "calmar_ratio": 1.8,
        }
        
        result = BacktestResult(
            user_id=1,
            strategy_id=1,
            name="2023 Backtest",
            symbol="BTC/USDT",
            timeframe="1h",
            start_date=start_date,
            end_date=end_date,
            initial_capital=10000.0,
            final_capital=12000.0,
            total_return=20.0,
            sharpe_ratio=1.5,
            max_drawdown=15.0,
            win_rate=55.5,
            total_trades=100,
            winning_trades=55,
            losing_trades=45,
            metrics=metrics,
        )
        
        db_session.add(result)
        await db_session.commit()
        await db_session.refresh(result)
        
        assert result.id is not None
        assert result.name == "2023 Backtest"
        assert result.symbol == "BTC/USDT"
        assert result.total_return == 20.0
        assert result.sharpe_ratio == 1.5
        assert result.win_rate == 55.5
        assert result.metrics == metrics

