"""
Custom middleware for the Trading API
"""
import time
import json
from typing import Callable, Dict, Any
from fastapi import Request, Response, HTTPException
from fastapi.middleware.base import BaseHTTPMiddleware
import redis.asyncio as redis
import jwt
from datetime import datetime, timedelta
import structlog

from config import settings

logger = structlog.get_logger(__name__)

class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for structured logging"""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start_time = time.time()
        
        # Extract request info
        request_id = request.headers.get("X-Request-ID", "unknown")
        client_ip = request.client.host if request.client else "unknown"
        user_agent = request.headers.get("User-Agent", "unknown")
        
        # Log request
        logger.info(
            "Request started",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client_ip=client_ip,
            user_agent=user_agent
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
                path=request.url.path,
                status_code=response.status_code,
                process_time=process_time
            )
            
            # Add headers
            response.headers["X-Process-Time"] = str(process_time)
            response.headers["X-Request-ID"] = request_id
            
            return response
            
        except Exception as e:
            process_time = time.time() - start_time
            logger.error(
                "Request failed",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                error=str(e),
                process_time=process_time,
                exc_info=True
            )
            raise

class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware"""
    
    def __init__(self, app):
        super().__init__(app)
        self.redis_client = None
    
    async def _get_redis_client(self):
        """Lazy initialization of Redis client"""
        if self.redis_client is None:
            self.redis_client = redis.from_url(
                settings.redis_url,
                decode_responses=True
            )
        return self.redis_client
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip rate limiting for certain paths
        if request.url.path.startswith(("/health", "/docs", "/redoc")):
            return await call_next(request)
        
        # Get client identifier (API key or IP)
        client_id = self._get_client_identifier(request)
        
        try:
            redis_client = await self._get_redis_client()
            
            # Check minute rate limit
            minute_key = f"rate_limit:{client_id}:minute:{int(time.time() / 60)}"
            minute_count = await redis_client.incr(minute_key)
            
            if minute_count == 1:
                await redis_client.expire(minute_key, 60)
            
            # Check hour rate limit
            hour_key = f"rate_limit:{client_id}:hour:{int(time.time() / 3600)}"
            hour_count = await redis_client.incr(hour_key)
            
            if hour_count == 1:
                await redis_client.expire(hour_key, 3600)
            
            # Check limits
            if minute_count > settings.rate_limit_per_minute:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Minute limit exceeded."
                )
            
            if hour_count > settings.rate_limit_per_hour:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Hour limit exceeded."
                )
            
            # Add rate limit headers
            response = await call_next(request)
            response.headers["X-RateLimit-Limit-Minute"] = str(settings.rate_limit_per_minute)
            response.headers["X-RateLimit-Remaining-Minute"] = str(settings.rate_limit_per_minute - minute_count)
            response.headers["X-RateLimit-Limit-Hour"] = str(settings.rate_limit_per_hour)
            response.headers["X-RateLimit-Remaining-Hour"] = str(settings.rate_limit_per_hour - hour_count)
            
            return response
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error("Rate limit check failed", error=str(e))
            # If rate limiting fails, allow the request (fail open)
            return await call_next(request)
    
    def _get_client_identifier(self, request: Request) -> str:
        """Get unique identifier for rate limiting"""
        # Try API key first
        api_key = request.headers.get(settings.api_key_header.lower())
        if api_key:
            return f"api_key:{api_key}"
        
        # Fall back to IP address
        return f"ip:{request.client.host}" if request.client else "unknown"

class AuthenticationMiddleware(BaseHTTPMiddleware):
    """Authentication middleware"""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Skip authentication for public endpoints
        public_paths = ["/", "/health", "/docs", "/redoc", "/api/v1/observability/metrics"]
        if request.url.path in public_paths or request.url.path.startswith("/health/"):
            return await call_next(request)
        
        # Check for API key
        api_key = request.headers.get(settings.api_key_header.lower())
        if not api_key:
            raise HTTPException(
                status_code=401,
                detail="API key required"
            )
        
        # Validate API key (in production, you'd check against a database)
        if not self._validate_api_key(api_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid API key"
            )
        
        # Add user context to request state
        request.state.user = {
            "api_key": api_key,
            "authenticated": True
        }
        
        return await call_next(request)
    
    def _validate_api_key(self, api_key: str) -> bool:
        """Validate API key (placeholder implementation)"""
        # In production, validate against database or external service
        # This is a simplified example
        return len(api_key) > 10  # Simple validation for example

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Add security headers to responses"""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        
        # Add security headers
        security_headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "X-XSS-Protection": "1; mode=block",
            "Strict-Transport-Security": "max-age=31536000; includeSubDomains" 
                if settings.is_production else "",
            "Content-Security-Policy": "default-src 'self'" 
                if settings.is_production else "",
            "Referrer-Policy": "strict-origin-when-cross-origin",
        }
        
        for header, value in security_headers.items():
            if value:  # Only add non-empty headers
                response.headers[header] = value
        
        return response
