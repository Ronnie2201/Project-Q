"""
Tests for Flask routes
"""
import pytest
from flask import Flask
from app.routes import register_routes
from app.services import TradingService


class TestRoutes:
    
    @pytest.fixture
    def app(self):
        app = Flask(__name__)
        app.config['TESTING'] = True
        
        # Mock trading service
        mock_service = Mock(spec=TradingService)
        mock_socketio = Mock()
        
        register_routes(app, mock_socketio, mock_service)
        
        return app
    
    @pytest.fixture
    def client(self, app):
        return app.test_client()
    
    def test_health_endpoint(self, client):
        response = client.get('/health')
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'healthy'
    
    def test_get_account(self, client, app):
        # Test with mocked service
        with app.test_client() as client:
            response = client.get('/api/account')
            assert response.status_code == 500  # Service is mocked, will fail
    
    def test_place_order_validation(self, client):
        # Test missing required fields
        response = client.post('/api/trade', json={
            'symbol': 'BTC/USDT',
            'side': 'buy'
            # Missing quantity
        })
        assert response.status_code == 400
        
        data = response.get_json()
        assert 'error' in data
