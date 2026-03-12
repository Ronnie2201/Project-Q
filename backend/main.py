
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from contextlib import asynccontextmanager
import uvicorn
import logging
from loguru import logger
from prometheus_fastapi_instrumentator import Instrumentator
import os
import sys

# Add the current directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import settings
from middleware import setup_middleware
from health import HealthCheck, health_router
from models import init_db, get_db_session
from ml.model_manager import ModelManager
from api.v1 import api_router

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Intercept standard logging with Loguru
class InterceptHandler(logging.Handler):
    def emit(self, record):
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )

logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

# Global variables
model_manager = None
security = HTTPBearer()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown events"""
    # Startup
    logger.info("Starting Trading Backend...")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"Debug mode: {settings.DEBUG}")
    
    # Initialize database
    await init_db()
    logger.info("Database initialized")
    
    # Initialize model manager
    global model_manager
    model_manager = ModelManager(models_dir=settings.ML_MODELS_DIR)
    await model_manager.load_all_models()
    logger.info(f"Loaded {len(model_manager.models)} ML models")
    
    # Start background tasks
    # await start_background_tasks()
    
    yield
    
    # Shutdown
    logger.info("Shutting down Trading Backend...")
    if model_manager:
        await model_manager.unload_all_models()
    # await stop_background_tasks()

# Create FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Backend for Automated Trading System with ML Predictions",
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    openapi_url="/openapi.json" if settings.DEBUG else None,
    lifespan=lifespan,
)

# Setup middleware
setup_middleware(app)

# Add CORS middleware
if settings.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[str(origin) for origin in settings.CORS_ORIGINS],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Add trusted host middleware
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=settings.ALLOWED_HOSTS if hasattr(settings, "ALLOWED_HOSTS") else ["*"],
)

# Setup Prometheus metrics
if settings.ENABLE_METRICS:
    instrumentator = Instrumentator()
    instrumentator.instrument(app).expose(app)

# Include routers
app.include_router(health_router, prefix="/health", tags=["health"])
app.include_router(api_router, prefix=settings.API_V1_STR)

# Root endpoint
@app.get("/")
async def root():
    return {
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "docs": "/docs" if settings.DEBUG else None,
        "health": "/health",
        "metrics": "/metrics" if settings.ENABLE_METRICS else None,
    }

# Health endpoint
@app.get("/health")
async def health():
    health_check = HealthCheck()
    return await health_check.check_all()

# Protected endpoint example
@app.get("/api/v1/protected")
async def protected_endpoint(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db_session=Depends(get_db_session),
):
    """Example protected endpoint"""
    # Verify token here
    # token = credentials.credentials
    
    return {
        "message": "This is a protected endpoint",
        "user": "authenticated_user",  # Replace with actual user from token
    }

# ML prediction endpoint
@app.post("/api/v1/predict")
async def predict(
    symbol: str,
    features: dict,
    model_name: str = "default",
    db_session=Depends(get_db_session),
):
    """Make predictions using ML models"""
    if not model_manager:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model manager not initialized"
        )
    
    try:
        prediction = await model_manager.predict(
            model_name=model_name,
            features=features,
            symbol=symbol
        )
        
        return {
            "symbol": symbol,
            "model": model_name,
            "prediction": prediction,
            "confidence": prediction.get("confidence", 0.0),
            "timestamp": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "path": request.url.path,
            "timestamp": datetime.utcnow().isoformat(),
        },
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "path": request.url.path,
            "timestamp": datetime.utcnow().isoformat(),
        },
    )

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
    )
