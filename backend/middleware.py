
from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
import time
import logging
from loguru import logger
import json
from typing import Dict, Any
from datetime import datetime
import uuid

from config import settings

# Rate limiter
limiter = Limiter(key_func=get_remote_address)

class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for logging requests and responses"""
    
    async def dispatch(self, request: Request, call_next):
        # Generate request ID
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        
        # Log request
        start_time = time.time()
        
        logger.info(
            "Request started",
            request_id=request_id,
            method=request.method,
            url=str(request.url),
            client_host=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
        )
        
        try:
            response = await call_next(request)
            
            # Calculate processing time
            process_time = time.time() - start_time
            
            # Log response
            logger.info(
                "Request completed",
                request_id=request_id,
                method=request.method,
                url=str(request.url),
                status_code=response.status_code,
                process_time=f"{process_time:.3f}s",
            )
            
            # Add headers
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Process-Time"] = f"{process_time:.3f}"
            
            return response
            
        except Exception as exc:
            # Calculate processing time
            process_time = time.time() - start_time
            
            # Log error
            logger.error(
                "Request failed",
                request_id=request_id,
                method=request.method,
                url=str(request.url),
                error=str(exc),
                process_time=f"{process_time:.3f}s",
                exc_info=True,
            )
            
            # Return error response
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Internal server error",
                    "request_id": request_id,
                    "timestamp": datetime.utcnow().isoformat(),
                },
            )

class MetricsMiddleware(BaseHTTPMiddleware):
    """Middleware for collecting metrics"""
    
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        
        try:
            response = await call_next(request)
            
            # Calculate metrics
            process_time = time.time() - start_time
            
            # Store metrics (could send to Prometheus, etc.)
            metrics = {
                "method": request.method,
                "endpoint": request.url.path,
                "status_code": response.status_code,
                "process_time": process_time,
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            # Add metrics header
            response.headers["X-Process-Time"] = f"{process_time:.3f}"
            
            return response
            
        except Exception:
            process_time = time.time() - start_time
            raise

class SecurityMiddleware(BaseHTTPMiddleware):
    """Security middleware"""
    
    async def dispatch(self, request: Request, call_next):
        # Add security headers
        response = await call_next(request)
        
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Content-Security-Policy"] = "default-src 'self'"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        
        return response

class AuthenticationMiddleware(BaseHTTPMiddleware):
    """Authentication middleware"""
    
    async def dispatch(self, request: Request, call_next):
        # Skip authentication for public endpoints
        public_paths = ["/health", "/docs", "/redoc", "/openapi.json", "/", "/metrics"]
        if any(request.url.path.startswith(path) for path in public_paths):
            return await call_next(request)
        
        # Check for API key
        api_key = request.headers.get(settings.API_KEY_HEADER)
        if not api_key:
            return JSONResponse(
                status_code=401,
                content={"error": "API key required"},
            )
        
        # Validate API key (implement your logic here)
        if not self.validate_api_key(api_key):
            return JSONResponse(
                status_code=401,
                content={"error": "Invalid API key"},
            )
        
        return await call_next(request)
    
    def validate_api_key(self, api_key: str) -> bool:
        """Validate API key"""
        # Implement your API key validation logic
        # For now, accept any non-empty key in development
        if settings.ENVIRONMENT == "development":
            return bool(api_key)
        
        # In production, implement proper validation
        # This could check against a database of valid keys
        return False

def setup_middleware(app: FastAPI):
    """Setup all middleware for the application"""
    
    # Add GZip middleware
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    
    # Add logging middleware
    app.add_middleware(LoggingMiddleware)
    
    # Add metrics middleware
    app.add_middleware(MetricsMiddleware)
    
    # Add security middleware
    app.add_middleware(SecurityMiddleware)
    
    # Add rate limiting if enabled
    if settings.ENABLE_RATE_LIMITING:
        app.state.limiter = limiter
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    
    # Add authentication middleware for API routes
    if settings.ENVIRONMENT == "production":
        app.add_middleware(AuthenticationMiddleware)
