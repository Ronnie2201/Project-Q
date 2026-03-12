// WebSocket Client for Real-time Trading Data

class TradingWebSocket {
    constructor() {
        this.socket = null;
        this.reconnectAttempts = 0;
        this.maxReconnectAttempts = 5;
        this.reconnectDelay = 1000;
        this.subscriptions = new Set();
        this.messageHandlers = new Map();
        this.isConnected = false;
        this.pendingMessages = [];
        
        this.init();
    }
    
    init() {
        this.connect();
        this.setupEventHandlers();
        this.setupMessageHandlers();
    }
    
    connect() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const host = window.location.host;
        const wsUrl = `${protocol}//${host}/ws`;
        
        this.socket = new WebSocket(wsUrl);
        
        this.socket.onopen = () => this.onOpen();
        this.socket.onmessage = (event) => this.onMessage(event);
        this.socket.onclose = () => this.onClose();
        this.socket.onerror = (error) => this.onError(error);
    }
    
    onOpen() {
        console.log('WebSocket connected');
        this.isConnected = true;
        this.reconnectAttempts = 0;
        
        this.updateConnectionStatus(true);
        this.showNotification('Connected to trading server', 'success');
        
        // Resubscribe to previous subscriptions
        this.subscriptions.forEach(symbol => {
            this.subscribeToMarket(symbol);
        });
        
        // Send pending messages
        this.pendingMessages.forEach(message => {
            this.send(message);
        });
        this.pendingMessages = [];
    }
    
    onMessage(event) {
        try {
            const data = JSON.parse(event.data);
            const { type, payload } = data;
            
            console.log('WebSocket message received:', type, payload);
            
            // Handle message by type
            if (this.messageHandlers.has(type)) {
                this.messageHandlers.get(type).forEach(handler => handler(payload));
            }
            
            // Default handlers
            switch(type) {
                case 'market_data':
                    this.handleMarketData(payload);
                    break;
                case 'order_update':
                    this.handleOrderUpdate(payload);
                    break;
                case 'account_update':
                    this.handleAccountUpdate(payload);
                    break;
                case 'trade_execution':
                    this.handleTradeExecution(payload);
                    break;
                case 'error':
                    this.handleError(payload);
                    break;
            }
            
        } catch (error) {
            console.error('Error parsing WebSocket message:', error);
        }
    }
    
    onClose() {
        console.log('WebSocket disconnected');
        this.isConnected = false;
        
        this.updateConnectionStatus(false);
        this.showNotification('Disconnected from trading server', 'error');
        
        this.attemptReconnect();
    }
    
    onError(error) {
        console.error('WebSocket error:', error);
    }
    
    attemptReconnect() {
        if (this.reconnectAttempts < this.maxReconnectAttempts) {
            this.reconnectAttempts++;
            const delay = this.reconnectDelay * Math.pow(2, this.reconnectAttempts - 1);
            
            console.log(`Attempting to reconnect in ${delay}ms (attempt ${this.reconnectAttempts})`);
            
            setTimeout(() => {
                this.connect();
            }, delay);
        } else {
            console.error('Max reconnection attempts reached');
            this.showNotification('Failed to connect to trading server', 'error');
        }
    }
    
    send(data) {
        if (this.isConnected && this.socket.readyState === WebSocket.OPEN) {
            const message = typeof data === 'string' ? data : JSON.stringify(data);
            this.socket.send(message);
        } else {
            console.log('WebSocket not connected, queuing message:', data);
            this.pendingMessages.push(data);
        }
    }
    
    subscribeToMarket(symbol) {
        const message = {
            type: 'subscribe_market',
            payload: { symbol }
        };
        
        this.send(message);
        this.subscriptions.add(symbol);
        
        console.log(`Subscribed to market data for ${symbol}`);
    }
    
    unsubscribeFromMarket(symbol) {
        const message = {
            type: 'unsubscribe_market',
            payload: { symbol }
        };
        
        this.send(message);
        this.subscriptions.delete(symbol);
        
        console.log(`Unsubscribed from market data for ${symbol}`);
    }
    
    requestIndicators(symbol, indicators = ['RSI', 'MACD', 'BB']) {
        const message = {
            type: 'get_indicators',
            payload: { symbol, indicators }
        };
        
        this.send(message);
    }
    
    placeOrder(orderData) {
        const message = {
            type: 'place_order',
            payload: orderData
        };
        
        this.send(message);
        return new Promise((resolve, reject) => {
            this.once('order_confirmation', (confirmation) => {
                if (confirmation.success) {
                    resolve(confirmation);
                } else {
                    reject(confirmation.error);
                }
            });
            
            // Set timeout for order placement
            setTimeout(() => {
                reject('Order placement timeout');
            }, 10000);
        });
    }
    
    cancelOrder(orderId) {
        const message = {
            type: 'cancel_order',
            payload: { order_id: orderId }
        };
        
        this.send(message);
    }
    
    setupEventHandlers() {
        // Connection status indicator
        const statusElement = document.getElementById('connectionStatus');
        const statusDot = document.querySelector('.status-dot');
        
        if (statusElement && statusDot) {
            this.updateConnectionStatus = (connected) => {
                statusElement.textContent = connected ? 'Connected' : 'Disconnected';
                statusDot.className = connected ? 'status-dot connected' : 'status-dot disconnected';
            };
        }
        
        // Auto-subscribe to common symbols
        window.addEventListener('load', () => {
            setTimeout(() => {
                this.subscribeToMarket('BTC/USDT');
                this.subscribeToMarket('ETH/USDT');
            }, 1000);
        });
    }
    
    setupMessageHandlers() {
        // Register message type handlers
        this.on('market_data', this.handleMarketData.bind(this));
        this.on('order_update', this.handleOrderUpdate.bind(this));
        this.on('account_update', this.handleAccountUpdate.bind(this));
        this.on('trade_execution', this.handleTradeExecution.bind(this));
        this.on('indicators_data', this.handleIndicatorsData.bind(this));
        this.on('error', this.handleError.bind(this));
    }
    
    handleMarketData(data) {
        // Update market data displays
        if (window.dashboard) {
            window.dashboard.handleMarketData(data);
        }
        
        // Update price charts if active
        if (window.tradingCharts && data.symbol === window.dashboard?.currentSymbol) {
            const chartData = {
                x: new Date(data.timestamp),
                o: data.open,
                h: data.high,
                l: data.low,
                c: data.close
            };
            
            window.tradingCharts.addChartData('priceChart', chartData);
        }
    }
    
    handleOrderUpdate(order) {
        // Notify user
        this.showNotification(`Order ${order.status}: ${order.symbol} ${order.side}`, 'info');
        
        // Update dashboard
        if (window.dashboard) {
            window.dashboard.handleOrderUpdate(order);
        }
    }
    
    handleAccountUpdate(accountData) {
        // Update dashboard
        if (window.dashboard) {
            window.dashboard.handleAccountUpdate(accountData);
        }
    }
    
    handleTradeExecution(trade) {
        // Show trade execution notification
        const side = trade.side === 'buy' ? 'Bought' : 'Sold';
        const message = `${side} ${trade.quantity} ${trade.symbol} at $${trade.price}`;
        
        this.showNotification(message, 'success');
        
        // Play sound notification (optional)
        this.playNotificationSound();
    }
    
    handleIndicatorsData(data) {
        // Update indicators display
        if (window.dashboard) {
            window.dashboard.updateIndicatorsFromData(data);
        }
    }
    
    handleError(error) {
        console.error('WebSocket error:', error);
        this.showNotification(`Error: ${error.message || 'Unknown error'}`, 'error');
    }
    
    // Event emitter pattern
    on(event, handler) {
        if (!this.messageHandlers.has(event)) {
            this.messageHandlers.set(event, []);
        }
        this.messageHandlers.get(event).push(handler);
    }
    
    off(event, handler) {
        if (this.messageHandlers.has(event)) {
            const handlers = this.messageHandlers.get(event);
            const index = handlers.indexOf(handler);
            if (index > -1) {
                handlers.splice(index, 1);
            }
        }
    }
    
    once(event, handler) {
        const onceHandler = (data) => {
            handler(data);
            this.off(event, onceHandler);
        };
        this.on(event, onceHandler);
    }
    
    // Utility functions
    showNotification(message, type = 'info') {
        // Use Toastify or similar library
        if (typeof Toastify === 'function') {
            Toastify({
                text: message,
                duration: 3000,
                gravity: 'top',
                position: 'right',
                backgroundColor: this.getNotificationColor(type),
                stopOnFocus: true
            }).showToast();
        } else {
            console.log(`${type.toUpperCase()}: ${message}`);
        }
    }
    
    getNotificationColor(type) {
        switch(type) {
            case 'success': return '#10b981';
            case 'error': return '#ef4444';
            case 'warning': return '#f59e0b';
            case 'info': return '#3b82f6';
            default: return '#64748b';
        }
    }
    
    playNotificationSound() {
        // Create and play a notification sound
        try {
            const audioContext = new (window.AudioContext || window.webkitAudioContext)();
            const oscillator = audioContext.createOscillator();
            const gainNode = audioContext.createGain();
            
            oscillator.connect(gainNode);
            gainNode.connect(audioContext.destination);
            
            oscillator.frequency.setValueAtTime(800, audioContext.currentTime);
            oscillator.frequency.setValueAtTime(600, audioContext.currentTime + 0.1);
            
            gainNode.gain.setValueAtTime(0.1, audioContext.currentTime);
            gainNode.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.2);
            
            oscillator.start(audioContext.currentTime);
            oscillator.stop(audioContext.currentTime + 0.2);
        } catch (error) {
            console.log('Audio context not supported');
        }
    }
    
    // Public API
    getSubscriptions() {
        return Array.from(this.subscriptions);
    }
    
    isSocketConnected() {
        return this.isConnected;
    }
    
    disconnect() {
        if (this.socket) {
            this.socket.close();
        }
    }
    
    reconnect() {
        this.reconnectAttempts = 0;
        this.connect();
    }
}

// Initialize WebSocket when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.tradingSocket = new TradingWebSocket();
});

// Export for use in other modules
window.TradingWebSocket = TradingWebSocket;

// WebSocket reconnection on visibility change
document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && 
        window.tradingSocket && 
        !window.tradingSocket.isSocketConnected()) {
        console.log('Page visible, attempting to reconnect WebSocket');
        window.tradingSocket.reconnect();
    }
});

// Keep connection alive with ping/pong
setInterval(() => {
    if (window.tradingSocket && window.tradingSocket.isSocketConnected()) {
        window.tradingSocket.send({ type: 'ping' });
    }
}, 30000);
