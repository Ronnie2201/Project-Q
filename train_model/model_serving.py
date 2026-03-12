"""
Model Serving Module
Serves trained models for inference via API
"""
import logging
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import pickle
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ValidationError
import uvicorn
import asyncio

from config import Config
from models.base_model import BaseModel as MLModel
from utils import setup_logging, load_artifacts
from schemas import PredictionRequest, PredictionResponse, ModelInfo, HealthCheck

logger = setup_logging(__name__)


class ModelServer:
    """FastAPI server for model serving"""
    
    def __init__(self, config: Config = None):
        """
        Initialize Model Server
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        self.app = FastAPI(
            title="Automated Trading Model API",
            description="API for serving trading prediction models",
            version="1.0.0"
        )
        self.models = {}
        self.model_metadata = {}
        
        # Setup CORS
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Setup routes
        self.setup_routes()
        
        # Initialize models
        self.initialize_models()
    
    def initialize_models(self):
        """Load all available models"""
        try:
            models_dir = self.config.MODEL_SAVE_PATH
            
            if not models_dir.exists():
                logger.warning(f"Models directory {models_dir} does not exist")
                return
            
            # Load each model file
            for model_file in models_dir.glob("*.pkl"):
                try:
                    model_name = model_file.stem.replace("_model", "")
                    
                    # Load model
                    with open(model_file, 'rb') as f:
                        model = pickle.load(f)
                    
                    self.models[model_name] = model
                    
                    # Store metadata
                    self.model_metadata[model_name] = {
                        'loaded_at': datetime.now().isoformat(),
                        'file_path': str(model_file),
                        'model_type': type(model).__name__,
                        'features': getattr(model, 'feature_names', []),
                        'version': getattr(model, 'version', '1.0.0')
                    }
                    
                    logger.info(f"Loaded model: {model_name}")
                    
                except Exception as e:
                    logger.error(f"Error loading model {model_file}: {str(e)}")
        
        except Exception as e:
            logger.error(f"Error initializing models: {str(e)}")
    
    def setup_routes(self):
        """Setup FastAPI routes"""
        
        @self.app.get("/", response_model=HealthCheck)
        async def health_check():
            """Health check endpoint"""
            return HealthCheck(
                status="healthy",
                timestamp=datetime.now().isoformat(),
                model_count=len(self.models)
            )
        
        @self.app.get("/models", response_model=List[ModelInfo])
        async def list_models():
            """List all available models"""
            models_info = []
            for name, metadata in self.model_metadata.items():
                models_info.append(ModelInfo(
                    name=name,
                    model_type=metadata['model_type'],
                    loaded_at=metadata['loaded_at'],
                    version=metadata['version'],
                    features=metadata['features']
                ))
            return models_info
        
        @self.app.post("/predict/{model_name}", response_model=PredictionResponse)
        async def predict(
            model_name: str,
            request: PredictionRequest,
            background_tasks: BackgroundTasks
        ):
            """Make predictions using specified model"""
            try:
                # Check if model exists
                if model_name not in self.models:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Model '{model_name}' not found"
                    )
                
                # Get model
                model = self.models[model_name]
                
                # Convert request to DataFrame
                features_df = pd.DataFrame([request.features])
                
                # Validate features
                expected_features = self.model_metadata[model_name]['features']
                if expected_features and len(expected_features) != len(request.features):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Expected {len(expected_features)} features, got {len(request.features)}"
                    )
                
                # Make prediction
                prediction = model.predict(features_df)
                
                # Calculate confidence if available
                confidence = None
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(features_df)
                    confidence = float(np.max(proba))
                
                # Generate trading signal
                signal = self.generate_signal(prediction[0])
                
                # Log prediction
                background_tasks.add_task(
                    self.log_prediction,
                    model_name=model_name,
                    request=request,
                    prediction=prediction[0],
                    signal=signal
                )
                
                return PredictionResponse(
                    prediction=float(prediction[0]),
                    confidence=confidence,
                    signal=signal,
                    timestamp=datetime.now().isoformat(),
                    model_version=self.model_metadata[model_name]['version']
                )
                
            except ValidationError as e:
                raise HTTPException(status_code=422, detail=str(e))
            except Exception as e:
                logger.error(f"Prediction error: {str(e)}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/batch_predict/{model_name}")
        async def batch_predict(
            model_name: str,
            requests: List[PredictionRequest]
        ):
            """Make batch predictions"""
            try:
                if model_name not in self.models:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Model '{model_name}' not found"
                    )
                
                model = self.models[model_name]
                
                # Convert to DataFrame
                features_list = [req.features for req in requests]
                features_df = pd.DataFrame(features_list)
                
                # Make predictions
                predictions = model.predict(features_df)
                
                # Generate responses
                responses = []
                for i, pred in enumerate(predictions):
                    signal = self.generate_signal(pred)
                    
                    responses.append({
                        'prediction': float(pred),
                        'signal': signal,
                        'timestamp': datetime.now().isoformat()
                    })
                
                return {
                    'predictions': responses,
                    'count': len(responses),
                    'model': model_name
                }
                
            except Exception as e:
                logger.error(f"Batch prediction error: {str(e)}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/model/{model_name}/info")
        async def get_model_info(model_name: str):
            """Get detailed information about a model"""
            if model_name not in self.model_metadata:
                raise HTTPException(
                    status_code=404,
                    detail=f"Model '{model_name}' not found"
                )
            
            return self.model_metadata[model_name]
        
        @self.app.post("/model/{model_name}/reload")
        async def reload_model(model_name: str):
            """Reload a specific model"""
            try:
                model_path = self.config.MODEL_SAVE_PATH / f"{model_name}_model.pkl"
                
                if not model_path.exists():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Model file for '{model_name}' not found"
                    )
                
                # Load model
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                
                # Update model
                self.models[model_name] = model
                self.model_metadata[model_name]['loaded_at'] = datetime.now().isoformat()
                self.model_metadata[model_name]['version'] = getattr(model, 'version', '1.0.0')
                
                logger.info(f"Reloaded model: {model_name}")
                
                return {
                    "message": f"Model '{model_name}' reloaded successfully",
                    "timestamp": datetime.now().isoformat()
                }
                
            except Exception as e:
                logger.error(f"Error reloading model: {str(e)}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/metrics")
        async def get_metrics():
            """Get model performance metrics"""
            try:
                metrics_path = self.config.ARTIFACTS_PATH / "evaluation_results.pkl"
                
                if not metrics_path.exists():
                    raise HTTPException(
                        status_code=404,
                        detail="Metrics not found"
                    )
                
                metrics = load_artifacts("evaluation_results")
                return metrics
                
            except Exception as e:
                logger.error(f"Error loading metrics: {str(e)}")
                raise HTTPException(status_code=500, detail=str(e))
    
    def generate_signal(self, prediction: float) -> str:
        """
        Generate trading signal from prediction
        
        Args:
            prediction: Model prediction
            
        Returns:
            Trading signal
        """
        # Define thresholds
        buy_threshold = 0.02
        sell_threshold = -0.02
        
        if prediction > buy_threshold:
            return "BUY"
        elif prediction < sell_threshold:
            return "SELL"
        else:
            return "HOLD"
    
    async def log_prediction(self, model_name: str, request: PredictionRequest,
                           prediction: float, signal: str):
        """
        Log prediction to file
        
        Args:
            model_name: Name of the model
            request: Prediction request
            prediction: Prediction value
            signal: Trading signal
        """
        try:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'model': model_name,
                'features': request.features,
                'prediction': prediction,
                'signal': signal,
                'metadata': request.metadata
            }
            
            log_file = self.config.LOGS_PATH / "predictions.log"
            
            with open(log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
            
        except Exception as e:
            logger.error(f"Error logging prediction: {str(e)}")
    
    def run_server(self, host: str = None, port: int = None):
        """
        Run the FastAPI server
        
        Args:
            host: Server host
            port: Server port
        """
        host = host or self.config.API_HOST
        port = port or self.config.API_PORT
        
        logger.info(f"Starting model server on {host}:{port}")
        
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            log_level="info"
        )


class ModelClient:
    """Client for interacting with the model server"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        """
        Initialize Model Client
        
        Args:
            base_url: Base URL of the model server
        """
        self.base_url = base_url
        import requests
        self.session = requests.Session()
    
    def health_check(self) -> bool:
        """Check if server is healthy"""
        try:
            response = self.session.get(f"{self.base_url}/")
            return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> List[Dict[str, Any]]:
        """List available models"""
        response = self.session.get(f"{self.base_url}/models")
        response.raise_for_status()
        return response.json()
    
    def predict(self, model_name: str, features: List[float], 
               metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Make prediction using specific model
        
        Args:
            model_name: Name of the model
            features: List of feature values
            metadata: Additional metadata
            
        Returns:
            Prediction response
        """
        request = {
            'features': features,
            'metadata': metadata or {}
        }
        
        response = self.session.post(
            f"{self.base_url}/predict/{model_name}",
            json=request
        )
        response.raise_for_status()
        return response.json()
    
    def batch_predict(self, model_name: str, features_list: List[List[float]],
                     metadata_list: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Make batch predictions
        
        Args:
            model_name: Name of the model
            features_list: List of feature lists
            metadata_list: List of metadata dictionaries
            
        Returns:
            Batch prediction response
        """
        requests = []
        for i, features in enumerate(features_list):
            metadata = metadata_list[i] if metadata_list and i < len(metadata_list) else {}
            requests.append({
                'features': features,
                'metadata': metadata
            })
        
        response = self.session.post(
            f"{self.base_url}/batch_predict/{model_name}",
            json=requests
        )
        response.raise_for_status()
        return response.json()
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model"""
        response = self.session.get(f"{self.base_url}/model/{model_name}/info")
        response.raise_for_status()
        return response.json()
    
    def reload_model(self, model_name: str) -> Dict[str, Any]:
        """Reload a specific model"""
        response = self.session.post(f"{self.base_url}/model/{model_name}/reload")
        response.raise_for_status()
        return response.json()


def start_server():
    """Start the model server"""
    config = Config()
    server = ModelServer(config)
    server.run_server()


if __name__ == "__main__":
    start_server()
