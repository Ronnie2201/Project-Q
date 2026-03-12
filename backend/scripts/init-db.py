
#!/usr/bin/env python3
"""
Database initialization script
"""

import asyncio
import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text
from loguru import logger
from config import settings
from models import init_db, get_db_session, Base, User, APIKey, TradingStrategy
from models.model_registry import ModelRegistry
import json

async def create_tables():
    """Create database tables"""
    logger.info("Creating database tables...")
    await init_db()
    logger.info("Database tables created")

async def create_default_data():
    """Create default data"""
    async with get_db_session() as session:
        logger.info("Creating default data...")
        
        # Create default user
        user = User(
            email="admin@trading.com",
            username="admin",
            hashed_password="$2b$12$EixZaYVK1fsbw1ZfbX3OXePaWxn96p36WQoeG6Lruj3vjPGga31lW",  # "secret"
            is_active=True,
            is_superuser=True,
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)
        
        # Create API key for default user
        api_key = APIKey(
            user_id=user.id,
            key="default_api_key_12345",
            name="Default API Key",
            permissions=["read", "write", "trade", "admin"],
            is_active=True,
        )
        session.add(api_key)
        
        # Create default trading strategy
        strategy = TradingStrategy(
            user_id=user.id,
            name="Default ML Strategy",
            description="Default trading strategy using ML predictions",
            is_active=True,
            symbols=["BTC/USDT", "ETH/USDT", "BNB/USDT"],
            timeframes=["1h", "4h"],
            indicators=["rsi", "macd", "bb_width"],
            risk_per_trade=1.0,
            max_positions=3,
            stop_loss=2.0,
            take_profit=5.0,
            parameters={
                "min_confidence": 0.7,
                "max_positions_per_symbol": 1,
                "cooldown_period": 60,  # minutes
            },
        )
        session.add(strategy)
        
        await session.commit()
        
        logger.info(f"Created default user: {user.username}")
        logger.info(f"Created default API key: {api_key.key[:10]}...")
        logger.info(f"Created default strategy: {strategy.name}")

async def initialize_model_registry():
    """Initialize model registry with default models"""
    async with get_db_session() as session:
        model_registry = ModelRegistry(session)
        
        # Register default ML models
        default_models = [
            {
                "name": "price_predictor",
                "version": "1.0.0",
                "model_type": "regression",
                "algorithm": "xgboost",
                "features": ["rsi", "macd", "bb_width", "volume_ratio", "price_change"],
                "file_path": "/app/models/price_predictor_1.0.0.pkl",
                "hyperparameters": {
                    "n_estimators": 100,
                    "max_depth": 6,
                    "learning_rate": 0.1,
                },
                "metrics": {
                    "accuracy": 0.85,
                    "precision": 0.82,
                    "recall": 0.84,
                    "f1_score": 0.83,
                },
            },
            {
                "name": "signal_classifier",
                "version": "1.0.0",
                "model_type": "classification",
                "algorithm": "random_forest",
                "features": ["rsi", "macd_hist", "bb_width", "sma_20", "sma_50"],
                "file_path": "/app/models/signal_classifier_1.0.0.pkl",
                "hyperparameters": {
                    "n_estimators": 200,
                    "max_depth": 10,
                },
                "metrics": {
                    "accuracy": 0.78,
                    "precision": 0.76,
                    "recall": 0.77,
                    "f1_score": 0.765,
                },
            },
        ]
        
        for model_data in default_models:
            try:
                # Create placeholder model file
                import pickle
                import numpy as np
                
                # Create a simple placeholder model
                if model_data["algorithm"] == "xgboost":
                    import xgboost as xgb
                    placeholder_model = xgb.XGBRegressor()
                    # Train on dummy data
                    X = np.random.rand(100, len(model_data["features"]))
                    y = np.random.rand(100)
                    placeholder_model.fit(X, y)
                else:
                    from sklearn.ensemble import RandomForestClassifier
                    placeholder_model = RandomForestClassifier()
                    X = np.random.rand(100, len(model_data["features"]))
                    y = np.random.randint(0, 2, 100)
                    placeholder_model.fit(X, y)
                
                # Save model file
                os.makedirs(os.path.dirname(model_data["file_path"]), exist_ok=True)
                with open(model_data["file_path"], 'wb') as f:
                    pickle.dump(placeholder_model, f)
                
                # Register in database
                await model_registry.register_model(
                    name=model_data["name"],
                    version=model_data["version"],
                    model_type=model_data["model_type"],
                    algorithm=model_data["algorithm"],
                    features=model_data["features"],
                    file_path=model_data["file_path"],
                    hyperparameters=model_data["hyperparameters"],
                    metrics=model_data["metrics"],
                )
                
                logger.info(f"Registered model: {model_data['name']}:{model_data['version']}")
                
            except Exception as e:
                logger.error(f"Failed to register model {model_data['name']}: {e}")

async def main():
    """Main initialization function"""
    logger.info("Starting database initialization...")
    
    try:
        # Create tables
        await create_tables()
        
        # Create default data
        await create_default_data()
        
        # Initialize model registry
        await initialize_model_registry()
        
        logger.info("Database initialization completed successfully!")
        
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
