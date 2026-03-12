// Dashboard Main JavaScript

class TradingDashboard {
    constructor() {
        this.socket = null;
        this.priceChart = null;
        this.currentSymbol = 'BTC/USDT';
        this.currentTimeframe = '1h';
        this.accountData = null;
        this.positions = [];
        this.orders = [];
        
        this.init();
    }
    
    async init() {
        this.setupEventListeners();
        await this.loadInitialData();
        this.setupWebSocket();
        this.setupChart();
        this.startDataRefresh();
    }
    
    setupEventListeners() {
        // Timeframe buttons
        document.querySelectorAll('.timeframe-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                document.querySelectorAll('.timeframe-btn').forEach(b => b.classList.remove('active'));
                e.target.classList.add('active');
                this.currentTimeframe = e.target.dataset.timeframe;
                this.updateChart();
            });
        });
        
        // Trading mode toggle
        document.getElementById('tradingMode').addEventListener('change', (e) => {
            const isLive = e.target.checked;
            this.updateTradingMode(isLive);
        });
        
        // Trade form submission
        document.getElementById('tradeForm').addEventListener('submit', (e) => {
            e.preventDefault();
            this.placeTrade();
        });
        
        // Order type change
        document.getElementById('tradeType').addEventListener('change', (e) => {
            const priceGroup = document.getElementById('priceGroup');
            priceGroup.style.display = e.target.value === 'limit' ? 'block' : 'none';
        });
        
        // Symbol search
        document.getElementById('symbolSearch').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                this.searchSymbol();
            }
        });
    }
    
    async loadInitialData() {
        try {
            // Load account data
            const accountResponse = await fetch('/api/account');
            this.accountData = await accountResponse.json();
            this.updateAccountDisplay();
            
            // Load positions
            const positionsResponse = await fetch('/api/positions');
            this.positions = await positionsResponse.json();
            this.updatePositionsTable();
            
            // Load orders
            const ordersResponse = await fetch('/api/orders');
            this.orders = await ordersResponse.json();
            this.updateOrdersTable();
            
            // Load performance
            const performanceResponse = await fetch('/api/performance');
            const performance = await performanceResponse.json();
            this.updatePerformanceDisplay(performance);
            
            // Load market data
            await this.updateMarketData();
            
        } catch (error) {
            console.error('Error loading initial data:', error);
            this.showToast('Failed to load initial data', 'error');
        }
    }
    
    setupWebSocket() {
        // WebSocket connection will be handled by websocket.js
        // This is just for dashboard-specific socket events
        if (window.tradingSocket) {
            this.socket = window.tradingSocket;
            
            this.socket.on('order_update', (order) => {
                this.handleOrderUpdate(order);
            });
            
            this.socket.on('market_data', (data) => {
                this.handleMarketData(data);
            });
            
            this.socket.on('account_update', (data) => {
                this.handleAccountUpdate(data);
            });
        }
    }
    
    setupChart() {
        const ctx = document.getElementById('priceChart').getContext('2d');
        
        this.priceChart = new Chart(ctx, {
            type: 'candlestick',
            data: {
                datasets: [{
                    label: this.currentSymbol,
                    data: [],
                    color: {
                        up: '#10b981',
                        down: '#ef4444',
                        unchanged: '#64748b'
                    }
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        type: 'time',
                        time: {
                            unit: 'hour'
                        }
                    },
                    y: {
                        position: 'right',
                        ticks: {
                            callback: function(value) {
                                return '$' + value.toFixed(2);
                            }
                        }
                    }
                },
                plugins: {
                    legend: {
                        display: false
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                const data = context.raw;
                                return [
                                    `Open: $${data.o.toFixed(2)}`,
                                    `High: $${data.h.toFixed(2)}`,
                                    `Low: $${data.l.toFixed(2)}`,
                                    `Close: $${data.c.toFixed(2)}`
                                ];
                            }
                        }
                    }
                }
            }
        });
        
        this.updateChart();
    }
    
    async updateChart() {
        try {
            const response = await fetch(`/api/ohlcv/${this.currentSymbol}?timeframe=${this.currentTimeframe}&limit=100`);
            const data = await response.json();
            
            const chartData = data.map(candle => ({
                x: new Date(candle.timestamp),
                o: candle.open,
                h: candle.high,
                l: candle.low,
                c: candle.close
            }));
            
            this.priceChart.data.datasets[0].data = chartData;
            this.priceChart.data.datasets[0].label = this.currentSymbol;
            this.priceChart.update();
            
        } catch (error) {
            console.error('Error updating chart:', error);
        }
    }
    
    updateAccountDisplay() {
        if (this.accountData) {
            document.getElementById('accountBalance').textContent = 
                `$${this.accountData.balance.toFixed(2)}`;
            
            const dailyPnl = this.accountData.daily_pnl;
            const dailyPnlElement = document.getElementById('dailyPnl');
            dailyPnlElement.textContent = 
                `${dailyPnl >= 0 ? '+' : ''}$${dailyPnl.toFixed(2)}`;
            dailyPnlElement.className = `pnl ${dailyPnl >= 0 ? 'positive' : 'negative'}`;
        }
    }
    
    updatePositionsTable() {
        const tbody = document.querySelector('#positionsTable tbody');
        tbody.innerHTML = '';
        
        this.positions.forEach(position => {
            const row = document.createElement('tr');
            
            row.innerHTML = `
                <td>${position.symbol}</td>
                <td>${position.quantity.toFixed(4)}</td>
                <td>$${position.entry_price.toFixed(2)}</td>
                <td>$${position.current_price.toFixed(2)}</td>
                <td class="${position.unrealized_pnl >= 0 ? 'text-success' : 'text-danger'}">
                    ${position.unrealized_pnl >= 0 ? '+' : ''}$${position.unrealized_pnl.toFixed(2)}
                    (${position.unrealized_pnl_percent.toFixed(2)}%)
                </td>
                <td>
                    <button class="btn btn-secondary btn-sm" onclick="dashboard.closePosition('${position.symbol}')">
                        Close
                    </button>
                </td>
            `;
            
            tbody.appendChild(row);
        });
    }
    
    updateOrdersTable() {
        const tbody = document.querySelector('#ordersTable tbody');
        tbody.innerHTML = '';
        
        this.orders.forEach(order => {
            const row = document.createElement('tr');
            
            row.innerHTML = `
                <td>${order.symbol}</td>
                <td class="${order.side === 'buy' ? 'text-success' : 'text-danger'}">
                    ${order.side.toUpperCase()}
                </td>
                <td>${order.type.toUpperCase()}</td>
                <td>${order.amount.toFixed(4)}</td>
                <td>${order.price ? '$' + order.price.toFixed(2) : 'Market'}</td>
                <td>
                    <span class="status-badge ${this.getOrderStatusClass(order.status)}">
                        ${order.status}
                    </span>
                </td>
                <td>
                    <button class="btn btn-danger btn-sm" onclick="dashboard.cancelOrder('${order.id}')">
                        Cancel
                    </button>
                </td>
            `;
            
            tbody.appendChild(row);
        });
    }
    
    updatePerformanceDisplay(performance) {
        document.getElementById('totalPnl').textContent = 
            `${performance.total_pnl >= 0 ? '+' : ''}$${performance.total_pnl.toFixed(2)}`;
        document.getElementById('totalPnl').className = 
            `value ${performance.total_pnl >= 0 ? 'positive' : 'negative'}`;
        
        document.getElementById('winRate').textContent = `${performance.win_rate}%`;
        document.getElementById('sharpeRatio').textContent = performance.sharpe_ratio.toFixed(2);
        document.getElementById('maxDrawdown').textContent = `${performance.max_drawdown.toFixed(2)}%`;
    }
    
    async updateMarketData() {
        try {
            // Update BTC price
            const btcResponse = await fetch('/api/ohlcv/BTC/USDT?timeframe=1h&limit=1');
            const btcData = await btcResponse.json();
            if (btcData.length > 0) {
                const btcPrice = btcData[0].close;
                const prevPrice = btcData[0].open;
                const change = ((btcPrice - prevPrice) / prevPrice * 100);
                
                document.getElementById('btcPrice').textContent = `$${btcPrice.toFixed(2)}`;
                const btcChange = document.getElementById('btcChange');
                btcChange.textContent = `${change >= 0 ? '+' : ''}${change.toFixed(2)}%`;
                btcChange.className = `change ${change >= 0 ? 'positive' : 'negative'}`;
            }
            
            // Update ETH price
            const ethResponse = await fetch('/api/ohlcv/ETH/USDT?timeframe=1h&limit=1');
            const ethData = await ethResponse.json();
            if (ethData.length > 0) {
                const ethPrice = ethData[0].close;
                const prevPrice = ethData[0].open;
                const change = ((ethPrice - prevPrice) / prevPrice * 100);
                
                document.getElementById('ethPrice').textContent = `$${ethPrice.toFixed(2)}`;
                const ethChange = document.getElementById('ethChange');
                ethChange.textContent = `${change >= 0 ? '+' : ''}${change.toFixed(2)}%`;
                ethChange.className = `change ${change >= 0 ? 'positive' : 'negative'}`;
            }
            
        } catch (error) {
            console.error('Error updating market data:', error);
        }
    }
    
    async searchSymbol() {
        const symbolInput = document.getElementById('symbolSearch');
        const symbol = symbolInput.value.trim().toUpperCase();
        
        if (!symbol.includes('/')) {
            this.showToast('Please enter symbol in format: BTC/USDT', 'warning');
            return;
        }
        
        this.currentSymbol = symbol;
        await this.updateChart();
        await this.updateIndicators();
        symbolInput.value = '';
    }
    
    async updateIndicators() {
        try {
            const response = await fetch('/api/indicators', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    symbol: this.currentSymbol,
                    indicators: ['RSI', 'MACD', 'BB']
                })
            });
            
            const data = await response.json();
            
            // Update RSI
            if (data.RSI) {
                document.getElementById('rsiValue').textContent = data.RSI.toFixed(2);
                const rsiBar = document.getElementById('rsiBar');
                const rsiWidth = Math.min(Math.max(data.RSI, 0), 100);
                rsiBar.style.width = `${rsiWidth}%`;
                rsiBar.style.backgroundColor = this.getRSIColor(data.RSI);
            }
            
            // Update MACD
            if (data.MACD) {
                document.getElementById('macdValue').textContent = data.MACD.toFixed(4);
            }
            
            // Update Bollinger Bands
            if (data.BB_upper && data.BB_lower) {
                const bbWidth = ((data.BB_upper - data.BB_lower) / data.BB_middle * 100).toFixed(2);
                document.getElementById('bbWidth').textContent = `${bbWidth}%`;
            }
            
        } catch (error) {
            console.error('Error updating indicators:', error);
        }
    }
    
    getRSIColor(rsi) {
        if (rsi > 70) return '#ef4444'; // Overbought - red
        if (rsi < 30) return '#10b981'; // Oversold - green
        return '#3b82f6'; // Neutral - blue
    }
    
    getOrderStatusClass(status) {
        switch(status.toLowerCase()) {
            case 'open': return 'info';
            case 'filled': return 'success';
            case 'partially_filled': return 'warning';
            case 'cancelled': return 'secondary';
            case 'rejected': return 'danger';
            default: return 'secondary';
        }
    }
    
    async placeTrade() {
        const symbol = document.getElementById('tradeSymbol').value;
        const side = document.getElementById('tradeSide').value;
        const orderType = document.getElementById('tradeType').value;
        const quantity = parseFloat(document.getElementById('tradeQuantity').value);
        const price = orderType === 'limit' ? parseFloat(document.getElementById('tradePrice').value) : null;
        
        if (!symbol || !quantity || (orderType === 'limit' && !price)) {
            this.showToast('Please fill all required fields', 'warning');
            return;
        }
        
        try {
            const response = await fetch('/api/trade', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    symbol,
                    side,
                    type: orderType,
                    quantity,
                    price
                })
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.showToast('Order placed successfully', 'success');
                closeTradeModal();
                await this.loadInitialData();
            } else {
                this.showToast(result.error || 'Failed to place order', 'error');
            }
            
        } catch (error) {
            console.error('Error placing trade:', error);
            this.showToast('Failed to place order', 'error');
        }
    }
    
    async cancelOrder(orderId) {
        if (!confirm('Are you sure you want to cancel this order?')) {
            return;
        }
        
        try {
            const response = await fetch(`/api/order/${orderId}`, {
                method: 'DELETE'
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.showToast('Order cancelled successfully', 'success');
                await this.loadInitialData();
            } else {
                this.showToast(result.error || 'Failed to cancel order', 'error');
            }
            
        } catch (error) {
            console.error('Error cancelling order:', error);
            this.showToast('Failed to cancel order', 'error');
        }
    }
    
    async closePosition(symbol) {
        if (!confirm(`Are you sure you want to close position for ${symbol}?`)) {
            return;
        }
        
        try {
            const position = this.positions.find(p => p.symbol === symbol);
            if (!position) {
                this.showToast('Position not found', 'error');
                return;
            }
            
            const response = await fetch('/api/trade', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    symbol,
                    side: 'sell',
                    type: 'market',
                    quantity: position.quantity
                })
            });
            
            const result = await response.json();
            
            if (response.ok) {
                this.showToast('Position closed successfully', 'success');
                await this.loadInitialData();
            } else {
                this.showToast(result.error || 'Failed to close position', 'error');
            }
            
        } catch (error) {
            console.error('Error closing position:', error);
            this.showToast('Failed to close position', 'error');
        }
    }
    
    updateTradingMode(isLive) {
        const mode = isLive ? 'live' : 'paper';
        
        fetch('/api/settings/trading-mode', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ mode })
        })
        .then(response => response.json())
        .then(data => {
            this.showToast(`Switched to ${mode} trading mode`, 'success');
        })
        .catch(error => {
            console.error('Error updating trading mode:', error);
            this.showToast('Failed to update trading mode', 'error');
        });
    }
    
    handleOrderUpdate(order) {
        this.showToast(`Order ${order.status}: ${order.symbol}`, 'info');
        this.loadInitialData();
    }
    
    handleMarketData(data) {
        // Update relevant market displays
        if (data.symbol === 'BTC/USDT') {
            document.getElementById('btcPrice').textContent = `$${data.price.toFixed(2)}`;
            const changeElement = document.getElementById('btcChange');
            changeElement.textContent = `${data.change >= 0 ? '+' : ''}${data.change.toFixed(2)}%`;
            changeElement.className = `change ${data.change >= 0 ? 'positive' : 'negative'}`;
        }
    }
    
    handleAccountUpdate(data) {
        this.accountData = data;
        this.updateAccountDisplay();
    }
    
    startDataRefresh() {
        // Refresh data every 30 seconds
        setInterval(() => {
            this.loadInitialData();
        }, 30000);
        
        // Update market data every 10 seconds
        setInterval(() => {
            this.updateMarketData();
        }, 10000);
    }
    
    showToast(message, type = 'info') {
        Toastify({
            text: message,
            duration: 3000,
            gravity: 'top',
            position: 'right',
            backgroundColor: this.getToastColor(type),
            stopOnFocus: true
        }).showToast();
    }
    
    getToastColor(type) {
        switch(type) {
            case 'success': return '#10b981';
            case 'error': return '#ef4444';
            case 'warning': return '#f59e0b';
            case 'info': return '#3b82f6';
            default: return '#64748b';
        }
    }
}

// Modal functions
function openTradeModal() {
    document.getElementById('tradeModal').style.display = 'block';
}

function closeTradeModal() {
    document.getElementById('tradeModal').style.display = 'none';
    document.getElementById('tradeForm').reset();
    document.getElementById('priceGroup').style.display = 'none';
}

// Initialize dashboard when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.dashboard = new TradingDashboard();
    
    // Close modal when clicking outside
    window.addEventListener('click', (event) => {
        const modal = document.getElementById('tradeModal');
        if (event.target === modal) {
            closeTradeModal();
        }
    });
});
