
"""
Model registry for managing ML models
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, and_
import json
import pickle
import hashlib
import os

from . import MLModel, Prediction, MarketData
from config import settings

class ModelRegistry:
    """Registry for managing ML models"""
    
    def __init__(self, db_session: AsyncSession):
        self.db_session = db_session
        self.models_cache: Dict[str, Any] = {}
        self.cache_expiry: Dict[str, datetime] = {}
        self.cache_ttl = timedelta(minutes=5)
    
    async def register_model(
        self,
        name: str,
        version: str,
        model_type: str,
        algorithm: str,
        features: List[str],
        file_path: str,
        hyperparameters: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, float]] = None,
    ) -> MLModel:
        """Register a new ML model"""
        # Check if model already exists
        stmt = select(MLModel).where(
            and_(
                MLModel.name == name,
                MLModel.version == version,
            )
        )
        result = await self.db_session.execute(stmt)
        existing_model = result.scalar_one_or_none()
        
        if existing_model:
            # Update existing model
            existing_model.model_type = model_type
            existing_model.algorithm = algorithm
            existing_model.features = features
            existing_model.file_path = file_path
            existing_model.hyperparameters = hyperparameters or {}
            
            if metrics:
                existing_model.accuracy = metrics.get("accuracy")
                existing_model.precision = metrics.get("precision")
                existing_model.recall = metrics.get("recall")
                existing_model.f1_score = metrics.get("f1_score")
            
            existing_model.updated_at = datetime.utcnow()
            existing_model.trained_at = datetime.utcnow()
            
            model = existing_model
        else:
            # Create new model
            model = MLModel(
                name=name,
                version=version,
                model_type=model_type,
                algorithm=algorithm,
                features=features,
                file_path=file_path,
                hyperparameters=hyperparameters or {},
                accuracy=metrics.get("accuracy") if metrics else None,
                precision=metrics.get("precision") if metrics else None,
                recall=metrics.get("recall") if metrics else None,
                f1_score=metrics.get("f1_score") if metrics else None,
                trained_at=datetime.utcnow(),
            )
            self.db_session.add(model)
        
        await self.db_session.commit()
        await self.db_session.refresh(model)
        
        # Clear cache
        self._clear_cache(name)
        
        return model
    
    async def get_model(self, name: str, version: Optional[str] = None) -> Optional[MLModel]:
        """Get a model by name and optional version"""
        cache_key = f"{name}:{version or 'latest'}"
        
        # Check cache
        if cache_key in self.models_cache:
            if datetime.utcnow() < self.cache_expiry.get(cache_key, datetime.utcnow()):
                return self.models_cache[cache_key]
            else:
                # Cache expired
                del self.models_cache[cache_key]
                del self.cache_expiry[cache_key]
        
        # Query database
        if version:
            stmt = select(MLModel).where(
                and_(
                    MLModel.name == name,
                    MLModel.version == version,
                    MLModel.status == "active",
                )
            )
        else:
            # Get latest version
            stmt = select(MLModel).where(
                and_(
                    MLModel.name == name,
                    MLModel.status == "active",
                )
            ).order_by(MLModel.updated_at.desc())
        
        result = await self.db_session.execute(stmt)
        model = result.scalar_one_or_none()
        
        # Cache the result
        if model:
            self.models_cache[cache_key] = model
            self.cache_expiry[cache_key] = datetime.utcnow() + self.cache_ttl
        
        return model
    
    async def get_active_models(self) -> List[MLModel]:
        """Get all active models"""
        stmt = select(MLModel).where(
            MLModel.status == "active"
        ).order_by(MLModel.name, MLModel.version.desc())
        
        result = await self.db_session.execute(stmt)
        return list(result.scalars().all())
    
    async def update_model_status(
        self,
        name: str,
        version: str,
        status: str,
        metrics: Optional[Dict[str, float]] = None,
    ) -> bool:
        """Update model status"""
        stmt = select(MLModel).where(
            and_(
                MLModel.name == name,
                MLModel.version == version,
            )
        )
        result = await self.db_session.execute(stmt)
        model = result.scalar_one_or_none()
        
        if not model:
            return False
        
        model.status = status
        model.updated_at = datetime.utcnow()
        
        if metrics:
            if "accuracy" in metrics:
                model.accuracy = metrics["accuracy"]
            if "precision" in metrics:
                model.precision = metrics["precision"]
            if "recall" in metrics:
                model.recall = metrics["recall"]
            if "f1_score" in metrics:
                model.f1_score = metrics["f1_score"]
        
        await self.db_session.commit()
        
        # Clear cache
        self._clear_cache(name)
        
        return True
    
    async def save_prediction(
        self,
        model_id: int,
        symbol: str,
        prediction: Dict[str, Any],
        features: Dict[str, Any],
        actual_result: Optional[Dict[str, Any]] = None,
        timestamp: Optional[datetime] = None,
    ) -> Prediction:
        """Save prediction result"""
        pred = Prediction(
            model_id=model_id,
            symbol=symbol,
            timestamp=timestamp or datetime.utcnow(),
            prediction=prediction,
            features=features,
            actual_result=actual_result,
        )
        
        self.db_session.add(pred)
        await self.db_session.commit()
        await self.db_session.refresh(pred)
        
        return pred
    
    async def get_predictions(
        self,
        model_id: Optional[int] = None,
        symbol: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 100,
    ) -> List[Prediction]:
        """Get predictions with filters"""
        stmt = select(Prediction)
        
        conditions = []
        if model_id:
            conditions.append(Prediction.model_id == model_id)
        if symbol:
            conditions.append(Prediction.symbol == symbol)
        if start_date:
            conditions.append(Prediction.timestamp >= start_date)
        if end_date:
            conditions.append(Prediction.timestamp <= end_date)
        
        if conditions:
            stmt = stmt.where(and_(*conditions))
        
        stmt = stmt.order_by(Prediction.timestamp.desc()).limit(limit)
        
        result = await self.db_session.execute(stmt)
        return list(result.scalars().all())
    
    async def get_model_performance(
        self,
        model_id: int,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Calculate model performance metrics"""
        predictions = await self.get_predictions(
            model_id=model_id,
            start_date=start_date,
            end_date=end_date,
            limit=1000,
        )
        
        if not predictions:
            return {}
        
        # Calculate metrics
        total = len(predictions)
        correct = 0
        confidence_sum = 0
        actual_results = []
        predicted_results = []
        
        for pred in predictions:
            if pred.actual_result and pred.prediction:
                predicted = pred.prediction.get("signal")
                actual = pred.actual_result.get("signal")
                confidence = pred.prediction.get("confidence", 0)
                
                if predicted and actual:
                    actual_results.append(actual)
                    predicted_results.append(predicted)
                    
                    if predicted == actual:
                        correct += 1
                        confidence_sum += confidence
        
        accuracy = correct / total if total > 0 else 0
        avg_confidence = confidence_sum / correct if correct > 0 else 0
        
        # Calculate additional metrics
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        metrics = {
            "total_predictions": total,
            "correct_predictions": correct,
            "accuracy": accuracy,
            "average_confidence": avg_confidence,
        }
        
        # Calculate classification metrics if we have enough data
        if len(actual_results) > 0 and len(predicted_results) > 0:
            try:
                metrics["precision"] = precision_score(
                    actual_results,
                    predicted_results,
                    average="weighted",
                    zero_division=0,
                )
                metrics["recall"] = recall_score(
                    actual_results,
                    predicted_results,
                    average="weighted",
                    zero_division=0,
                )
                metrics["f1_score"] = f1_score(
                    actual_results,
                    predicted_results,
                    average="weighted",
                    zero_division=0,
                )
            except Exception:
                pass
        
        return metrics
    
    async def cleanup_old_predictions(
        self,
        days_to_keep: int = 30,
    ) -> int:
        """Clean up old predictions"""
        cutoff_date = datetime.utcnow() - timedelta(days=days_to_keep)
        
        stmt = select(Prediction).where(
            Prediction.created_at < cutoff_date
        )
        result = await self.db_session.execute(stmt)
        old_predictions = list(result.scalars().all())
        
        count = len(old_predictions)
        
        for pred in old_predictions:
            await self.db_session.delete(pred)
        
        await self.db_session.commit()
        
        return count
    
    def _clear_cache(self, model_name: str):
        """Clear cache for a model"""
        keys_to_remove = [
            key for key in self.models_cache.keys()
            if key.startswith(f"{model_name}:")
        ]
        
        for key in keys_to_remove:
            del self.models_cache[key]
            del self.cache_expiry[key]
    
    async def generate_model_hash(
        self,
        name: str,
        version: str,
        features: List[str],
        hyperparameters: Dict[str, Any],
    ) -> str:
        """Generate a hash for model identification"""
        data = {
            "name": name,
            "version": version,
            "features": sorted(features),
            "hyperparameters": sorted(hyperparameters.items()),
        }
        
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()[:16]
    
    async def get_model_file_path(
        self,
        name: str,
        version: str,
        ensure_dir: bool = True,
    ) -> str:
        """Get file path for a model"""
        models_dir = settings.ML_MODELS_DIR
        
        if ensure_dir and not os.path.exists(models_dir):
            os.makedirs(models_dir, exist_ok=True)
        
        # Sanitize filename
        safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).rstrip()
        safe_version = "".join(c for c in version if c.isalnum() or c in ('.', '-', '_')).rstrip()
        
        filename = f"{safe_name}_{safe_version}.pkl"
        return os.path.join(models_dir, filename)
    
    async def save_model_file(
        self,
        model: Any,
        file_path: str,
    ) -> bool:
        """Save model to file"""
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(model, f)
            return True
        except Exception as e:
            print(f"Error saving model file: {e}")
            return False
    
    async def load_model_file(
        self,
        file_path: str,
    ) -> Optional[Any]:
        """Load model from file"""
        try:
            if not os.path.exists(file_path):
                return None
            
            with open(file_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading model file: {e}")
            return None
