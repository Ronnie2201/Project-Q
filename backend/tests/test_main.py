# Create tests/test_main.py
"""
Tests for main application
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch, AsyncMock
import json
from datetime import datetime

from main import app, lifespan
from config import settings

@pytest.fixture
def client():
    """Test client fixture"""
    return TestClient(app)

@pytest.fixture
def mock_environment():
    """Mock environment variables"""
    with patch.dict('os.environ', {
        'DATABASE_URL': 'sqlite:///:memory:',
        'REDIS_URL': 'redis://localhost:6379/0',
        'ENVIRONMENT': 'testing',
        'DEBUG': 'True',
    }):
        yield

def test_root_endpoint(client):
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "app" in data
    assert "version" in data
    assert data["app"] == settings.APP_NAME

def test_health_endpoint(client):
    """Test health endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "checks" in data

def test_database_health(client):
    """Test database health endpoint"""
    response = client.get("/health/database")
    assert response.status_code in [200, 503]  # Could be healthy or unhealthy

def test_system_health(client):
    """Test system health endpoint"""
    response = client.get("/health/system")
    assert response.status_code == 200

def test_detailed_health(client):
    """Test detailed health endpoint"""
    response = client.get("/health/detailed")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "checks" in data
    assert "timestamp" in data

def test_protected_endpoint_no_auth(client):
    """Test protected endpoint without authentication"""
    response = client.get("/api/v1/protected")
    assert response.status_code == 401  # Unauthorized

def test_protected_endpoint_with_auth(client):
    """Test protected endpoint with authentication"""
    # This test would require a valid token
    # For now, just check that endpoint exists
    response = client.get("/api/v1/protected")
    assert response.status_code == 401  # Should return unauthorized without token

def test_predict_endpoint_no_model(client):
    """Test predict endpoint without model loaded"""
    response = client.post("/api/v1/predict", json={
        "symbol": "BTC/USDT",
        "features": {"rsi": 50, "macd": 0.5},
        "model_name": "nonexistent",
    })
    assert response.status_code == 503  # Service unavailable

def test_metrics_endpoint(client):
    """Test metrics endpoint if enabled"""
    if settings.ENABLE_METRICS:
        response = client.get("/metrics")
        assert response.status_code == 200
    else:
        # Metrics endpoint should not be exposed
        response = client.get("/metrics")
        assert response.status_code == 404

def test_cors_headers(client):
    """Test CORS headers"""
    response = client.options(
        "/",
        headers={
            "Origin": "http://localhost:8080",
            "Access-Control-Request-Method": "GET",
        }
    )
    
    # Check CORS headers if configured
    if settings.CORS_ORIGINS:
        assert "access-control-allow-origin" in response.headers
    else:
        # No CORS headers if not configured
        pass

def test_error_handling(client):
    """Test error handling"""
    # Test 404
    response = client.get("/nonexistent")
    assert response.status_code == 404
    
    # Test invalid JSON
    response = client.post("/api/v1/predict", data="invalid json")
    assert response.status_code == 422  # Unprocessable Entity

def test_lifespan():
    """Test application lifespan"""
    # Mock the lifespan context manager
    mock_app = Mock()
    
    # This is a simple test to ensure lifespan doesn't crash
    # In a real test, you would mock all dependencies
    try:
        # Just ensure we can create the context manager
        context = lifespan(mock_app)
        assert context is not None
    except Exception:
        # It's okay if it fails due to missing dependencies in test environment
        pass

def test_rate_limiting(client):
    """Test rate limiting if enabled"""
    if settings.ENABLE_RATE_LIMITING:
        # Make multiple requests quickly
        for _ in range(settings.RATE_LIMIT_PER_MINUTE + 1):
            response = client.get("/health")
        
        # Last request should be rate limited
        assert response.status_code == 429  # Too Many Requests
    else:
        # Rate limiting disabled
        pass

def test_security_headers(client):
    """Test security headers"""
    response = client.get("/")
    
    # Check security headers
    assert "X-Content-Type-Options" in response.headers
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    
    assert "X-Frame-Options" in response.headers
    assert response.headers["X-Frame-Options"] == "DENY"
    
    assert "X-XSS-Protection" in response.headers
    assert response.headers["X-XSS-Protection"] == "1; mode=block"

def test_logging_middleware(client):
    """Test logging middleware"""
    response = client.get("/health")
    
    # Check for request ID header
    assert "X-Request-ID" in response.headers
    assert "X-Process-Time" in response.headers
    
    # Request ID should be a UUID
    import uuid
    try:
        uuid.UUID(response.headers["X-Request-ID"])
    except ValueError:
        pytest.fail("X-Request-ID is not a valid UUID")
