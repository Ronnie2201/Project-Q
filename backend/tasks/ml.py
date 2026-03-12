# Create tasks/ml.py
"""
Machine Learning tasks
"""

from celery import Task
from loguru import logger
from datetime import datetime, timedelta
import asyncio
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import json

from config import settings
from models import get_db_session, MLModel, MarketData, Prediction
from models.model_registry import ModelRegistry
from ml.model_manager import ModelManager

class MLTask(Task):
    """Base ML task with error handling"""
    
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"ML task {task_id} failed: {exc}")
        super().on_failure(exc, task_id, args, kwargs, einfo)

from celery_app import app

@app.task(base=MLTask, bind=True, max_retries=3)
def train_model(
    self,
    name: str,
    version: str,
    model_type: str,
    algorithm: str,
    features: List[str],
    training_data: Dict[str, Any],
    hyperparameters: Optional[Dict[str, Any]] = None,
):
    """Train a new ML model"""
    try:
        result = asyncio.run(_train_model(
            name, version, model_type, algorithm, features,
            training_data, hyperparameters
        ))
        return result
    except Exception as exc:
        logger.error(f"Failed to train model {name}:{version}: {exc}")
        raise self.retry(exc=exc, countdown=300)  # Retry in 5 minutes

async def _train_model(
    name: str,
    version: str,
    model_type: str,
    algorithm: str,
    features: List[str],
    training_data: Dict[str, Any],
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Async function to train model"""
    async with get_db_session() as session:
        model_registry = ModelRegistry(session)
        model_manager = ModelManager()
        
        # Prepare training data
        X = np.array(training_data["X"])
        y = np.array(training_data["y"])
        
        # Train model
        result = await model_manager.train_model(
            name=name,
            version=version,
            model_type=model_type,
            algorithm=algorithm,
            features=features,
            X=X,
            y=y,
            hyperparameters=hyperparameters,
        )
        
        return result

@app.task(base=MLTask, bind=True)
def generate_predictions(self, symbols: Optional[List[str]] = None):
    """Generate predictions for symbols using ML models"""
    try:
        asyncio.run(_generate_predictions(symbols))
    except Exception as exc:
        logger.error(f"Failed to generate predictions: {exc}")

async def _generate_predictions(symbols: Optional[List[str]] = None):
    """Async function to generate predictions"""
    async with get_db_session() as session:
        model_registry = ModelRegistry(session)
        model_manager = ModelManager()
        
        # Get active models
        models = await model_registry.get_active_models()
        
        if not models:
            logger.info("No active models found")
            return
        
        # Get symbols to predict
        if not symbols:
            # Get all symbols from recent market data
            from sqlalchemy import select, distinct
            stmt = select(distinct(MarketData.symbol)).where(
                MarketData.timestamp >= datetime.utcnow() - timedelta(hours=24)
            )
            result = await session.execute(stmt)
            symbols = [row[0] for row in result.fetchall()]
        
        for symbol in symbols:
            for model_info in models:
                try:
                    # Load model
                    model = await model_manager.load_model(model_info.name, model_info.version)
                    if not model:
                        continue
                    
                    # Get features for symbol
                    features = await _get_features_for_symbol(session, symbol, model_info.features)
                    if not features:
                        continue
                    
                    # Make prediction
                    prediction = await model_manager.predict(
                        model_name=model_info.name,
                        features=features,
                        symbol=symbol,
                        version=model_info.version,
                    )
                    
                    logger.info(f"Prediction for {symbol} using {model_info.name}: {prediction}")
                    
                except Exception as e:
                    logger.error(f"Error predicting {symbol} with {model_info.name}: {e}")

async def _get_features_for_symbol(
    session,
    symbol: str,
    required_features: List[str],
    lookback_period: int = 100
) -> Optional[Dict[str, Any]]:
    """Get features for a symbol"""
    from sqlalchemy import select
    stmt = select(MarketData).where(
        MarketData.symbol == symbol
    ).order_by(MarketData.timestamp.desc()).limit(lookback_period)
    
    result = await session.execute(stmt)
    market_data = result.scalars().all()
    
    if not market_data:
        return None
    
    # Convert to DataFrame
    data = []
    for md in market_data:
        data.append({
            "timestamp": md.timestamp,
            "open": md.open,
            "high": md.high,
            "low": md.low,
            "close": md.close,
            "volume": md.volume,
            **json.loads(md.indicators) if md.indicators else {},
        })
    
    df = pd.DataFrame(data).sort_values("timestamp")
    
    # Calculate features
    features = {}
    
    # Price features
    if "price_change" in required_features:
        features["price_change"] = (df["close"].iloc[-1] - df["close"].iloc[0]) / df["close"].iloc[0]
    
    if "volatility" in required_features:
        returns = df["close"].pct_change().dropna()
        features["volatility"] = returns.std()
    
    # Volume features
    if "volume_change" in required_features:
        features["volume_change"] = (df["volume"].iloc[-1] - df["volume"].mean()) / df["volume"].std()
    
    # Technical indicators (simplified)
    if "rsi" in required_features:
        # Calculate RSI
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        features["rsi"] = rsi.iloc[-1]
    
    if "sma_20" in required_features:
        features["sma_20"] = df["close"].rolling(window=20).mean().iloc[-1]
    
    if "sma_50" in required_features:
        features["sma_50"] = df["close"].rolling(window=50).mean().iloc[-1]
    
    return features

@app.task(base=MLTask, bind=True, max_retries=3)
def retrain_models(self):
    """Retrain ML models with new data"""
    try:
        asyncio.run(_retrain_models())
    except Exception as exc:
        logger.error(f"Failed to retrain models: {exc}")
        raise self.retry(exc=exc, countdown=3600)  # Retry in 1 hour

async def _retrain_models():
    """Async function to retrain models"""
    async with get_db_session() as session:
        model_registry = ModelRegistry(session)
        model_manager = ModelManager()
        
        # Get all active models
        models = await model_registry.get_active_models()
        
        for model_info in models:
            try:
                # Check if model needs retraining
                if model_info.trained_at and model_info.trained_at > datetime.utcnow() - timedelta(days=7):
                    logger.info(f"Model {model_info.name}:{model_info.version} was recently trained, skipping")
                    continue
                
                # Get new training data
                training_data = await _get_training_data(session, model_info.features)
                if not training_data:
                    continue
                
                # Retrain model
                logger.info(f"Retraining model {model_info.name}:{model_info.version}")
                
                # This would involve:
                # 1. Loading the existing model
                # 2. Getting new data
                # 3. Retraining (incremental or full)
                # 4. Saving and updating the model
                
            except Exception as e:
                logger.error(f"Error retraining model {model_info.name}:{model_info.version}: {e}")

async def _get_training_data(session, features: List[str]) -> Optional[Dict[str, Any]]:
    """Get training data for model retraining"""
    # This would implement logic to collect and prepare training data
    # For now, return empty dict
    return {"X": [], "y": []}

@app.task(base=MLTask, bind=True)
def evaluate_model(self, name: str, version: str):
    """Evaluate model performance"""
    try:
        result = asyncio.run(_evaluate_model(name, version))
        return result
    except Exception as exc:
        logger.error(f"Failed to evaluate model {name}:{version}: {exc}")

async def _evaluate_model(name: str, version: str) -> Dict[str, Any]:
    """Async function to evaluate model"""
    async with get_db_session() as session:
        model_registry = ModelRegistry(session)
        
        # Get model
        model_info = await model_registry.get_model(name, version)
        if not model_info:
            return {"error": "Model not found"}
        
        # Calculate performance metrics
        metrics = await model_registry.get_model_performance(
            model_id=model_info.id,
            start_date=datetime.utcnow() - timedelta(days=30),
        )
        
        return {
            "model": f"{name}:{version}",
            "metrics": metrics,
            "evaluated_at": datetime.utcnow().isoformat(),
        }

@app.task(base=MLTask, bind=True)
def cleanup_models(self, keep_versions: int = 3):
    """Clean up old model versions"""
    try:
        result = asyncio.run(_cleanup_models(keep_versions))
        return result
    except Exception as exc:
        logger.error(f"Failed to cleanup models: {exc}")

async def _cleanup_models(keep_versions: int = 3) -> Dict[str, Any]:
    """Async function to cleanup old models"""
    async with get_db_session() as session:
        model_registry = ModelRegistry(session)
        
        # Get all models grouped by name
        from sqlalchemy import select, func
        stmt = select(
            MLModel.name,
            func.count(MLModel.id).label('count')
        ).group_by(MLModel.name)
        
        result = await session.execute(stmt)
        model_counts = result.fetchall()
        
        deleted = 0
        
        for name, count in model_counts:
            if count > keep_versions:
                # Get old versions to delete
                stmt = select(MLModel).where(
                    MLModel.name == name
                ).order_by(
                    MLModel.updated_at.desc()
                ).offset(keep_versions)
                
                result = await session.execute(stmt)
                old_models = result.scalars().all()
                
                for model in old_models:
                    # Delete model file
                    import os
                    if os.path.exists(model.file_path):
                        os.remove(model.file_path)
                    
                    # Delete from database
                    await session.delete(model)
                    deleted += 1
        
        await session.commit()
        
        return {
            "deleted_models": deleted,
            "keep_versions": keep_versions,
        }
