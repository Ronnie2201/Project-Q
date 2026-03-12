from flask import Flask, render_template
from flask_socketio import SocketIO
from flask_cors import CORS
import logging
from app.routes import register_routes
from app.services import TradingService
from monitoring.metrics import setup_metrics
import structlog

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger(__name__)

def create_app():
    """Application factory"""
    app = Flask(__name__)
    CORS(app)
    
    # Configuration
    from config import config
    app.config.from_object(config)
    
    # Initialize SocketIO
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')
    
    # Setup monitoring
    if config.ENABLE_METRICS:
        setup_metrics(app)
    
    # Initialize trading service
    trading_service = TradingService(config)
    
    # Register routes
    register_routes(app, socketio, trading_service)
    
    @app.route('/')
    def index():
        return render_template('index.html')
    
    @app.route('/health')
    def health():
        return {'status': 'healthy', 'service': 'trading-dashboard'}
    
    @socketio.on('connect')
    def handle_connect():
        logger.info("Client connected")
        socketio.emit('connected', {'data': 'Connected to trading dashboard'})
    
    @socketio.on('disconnect')
    def handle_disconnect():
        logger.info("Client disconnected")
    
    return app, socketio

app, socketio = create_app()

if __name__ == '__main__':
    logger.info("Starting Trading Dashboard", 
                host=app.config.get('HOST'), 
                port=app.config.get('PORT'))
    
    socketio.run(
        app,
        host=app.config.get('HOST'),
        port=app.config.get('PORT'),
        debug=app.config.get('DEBUG'),
        use_reloader=False
    )
