from flask import request, jsonify, render_template
from flask_socketio import emit
import structlog
from .services import TradingService
from .utils import validate_symbol, calculate_performance

logger = structlog.get_logger(__name__)

def register_routes(app, socketio, trading_service: TradingService):
    """Register all application routes"""
    
    @app.route('/api/account', methods=['GET'])
    def get_account():
        """Get account information"""
        try:
            account_info = trading_service.get_account_info()
            return jsonify(account_info)
        except Exception as e:
            logger.error("Failed to get account info", error=str(e))
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/positions', methods=['GET'])
    def get_positions():
        """Get current positions"""
        try:
            positions = trading_service.get_positions()
            return jsonify(positions)
        except Exception as e:
            logger.error("Failed to get positions", error=str(e))
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/orders', methods=['GET'])
    def get_orders():
        """Get open orders"""
        try:
            orders = trading_service.get_open_orders()
            return jsonify(orders)
        except Exception as e:
            logger.error("Failed to get orders", error=str(e))
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/ohlcv/<symbol>', methods=['GET'])
    def get_ohlcv(symbol):
        """Get OHLCV data for a symbol"""
        try:
            timeframe = request.args.get('timeframe', '1h')
            limit = int(request.args.get('limit', 100))
            
            if not validate_symbol(symbol):
                return jsonify({'error': 'Invalid symbol'}), 400
            
            data = trading_service.get_ohlcv(symbol, timeframe, limit)
            return jsonify(data)
        except Exception as e:
            logger.error("Failed to get OHLCV data", symbol=symbol, error=str(e))
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/performance', methods=['GET'])
    def get_performance():
        """Get trading performance metrics"""
        try:
            trades = trading_service.get_trade_history()
            performance = calculate_performance(trades)
            return jsonify(performance)
        except Exception as e:
            logger.error("Failed to get performance", error=str(e))
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/trade', methods=['POST'])
    def place_order():
        """Place a new order"""
        try:
            data = request.get_json()
            required_fields = ['symbol', 'side', 'quantity']
            
            if not all(field in data for field in required_fields):
                return jsonify({'error': 'Missing required fields'}), 400
            
            order = trading_service.place_order(
                symbol=data['symbol'],
                side=data['side'],
                quantity=float(data['quantity']),
                order_type=data.get('type', 'market'),
                price=data.get('price')
            )
            
            # Emit real-time update
            socketio.emit('order_update', order)
            
            return jsonify(order)
        except Exception as e:
            logger.error("Failed to place order", error=str(e))
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/order/<order_id>', methods=['DELETE'])
    def cancel_order(order_id):
        """Cancel an order"""
        try:
            result = trading_service.cancel_order(order_id)
            
            if result:
                socketio.emit('order_cancelled', {'order_id': order_id})
                return jsonify({'success': True})
            else:
                return jsonify({'error': 'Order not found or already cancelled'}), 404
        except Exception as e:
            logger.error("Failed to cancel order", order_id=order_id, error=str(e))
            return jsonify({'error': str(e)}), 500
    
    # WebSocket event handlers
    @socketio.on('subscribe_market')
    def handle_subscription(data):
        """Subscribe to market data updates"""
        symbol = data.get('symbol')
        if symbol:
            logger.info("Client subscribed to market data", symbol=symbol)
            emit('subscription_confirmed', {'symbol': symbol})
    
    @socketio.on('unsubscribe_market')
    def handle_unsubscription(data):
        """Unsubscribe from market data"""
        symbol = data.get('symbol')
        if symbol:
            logger.info("Client unsubscribed from market data", symbol=symbol)
    
    @socketio.on('get_indicators')
    def handle_get_indicators(data):
        """Calculate and return technical indicators"""
        symbol = data.get('symbol')
        indicators = data.get('indicators', ['RSI', 'MACD', 'BB'])
        
        if symbol:
            try:
                indicator_data = trading_service.calculate_indicators(symbol, indicators)
                emit('indicators_data', indicator_data)
            except Exception as e:
                logger.error("Failed to calculate indicators", error=str(e))
                emit('error', {'message': str(e)})
