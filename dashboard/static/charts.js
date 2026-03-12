// Charts Configuration and Utilities

class TradingCharts {
    constructor() {
        this.charts = new Map();
        this.theme = 'dark';
    }
    
    init() {
        this.setupTheme();
        this.setupChartDefaults();
    }
    
    setupTheme() {
        // Detect current theme
        this.theme = document.body.classList.contains('light-theme') ? 'light' : 'dark';
        
        // Observe theme changes
        const observer = new MutationObserver((mutations) => {
            mutations.forEach((mutation) => {
                if (mutation.attributeName === 'class') {
                    this.theme = document.body.classList.contains('light-theme') ? 'light' : 'dark';
                    this.updateAllChartsTheme();
                }
            });
        });
        
        observer.observe(document.body, { attributes: true });
    }
    
    setupChartDefaults() {
        // Configure Chart.js defaults
        Chart.defaults.font.family = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif";
        Chart.defaults.color = this.theme === 'dark' ? '#cbd5e1' : '#64748b';
        Chart.defaults.borderColor = this.theme === 'dark' ? '#334155' : '#e2e8f0';
        Chart.defaults.backgroundColor = this.theme === 'dark' ? '#1e293b' : '#ffffff';
        
        // Register candlestick chart type
        this.registerCandlestickChart();
    }
    
    registerCandlestickChart() {
        // Custom candlestick chart controller
        Chart.register({
            id: 'candlestick',
            beforeDraw: (chart, args, options) => {
                const { ctx } = chart;
                const meta = chart.getDatasetMeta(0);
                
                ctx.save();
                
                meta.data.forEach((point, index) => {
                    const dataset = chart.data.datasets[0];
                    const data = dataset.data[index];
                    
                    if (!data) return;
                    
                    const { x, y, o, h, l, c } = data;
                    const xPos = point.x;
                    const openPos = chart.scales.y.getPixelForValue(o);
                    const closePos = chart.scales.y.getPixelForValue(c);
                    const highPos = chart.scales.y.getPixelForValue(h);
                    const lowPos = chart.scales.y.getPixelForValue(l);
                    
                    // Determine candle color
                    const color = c >= o ? 
                        (dataset.color?.up || '#10b981') : 
                        (dataset.color?.down || '#ef4444');
                    
                    // Draw wick
                    ctx.strokeStyle = color;
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.moveTo(xPos, highPos);
                    ctx.lineTo(xPos, lowPos);
                    ctx.stroke();
                    
                    // Draw candle body
                    ctx.fillStyle = color;
                    const candleWidth = chart.scales.x.width / dataset.data.length * 0.7;
                    const candleX = xPos - candleWidth / 2;
                    const candleTop = Math.min(openPos, closePos);
                    const candleHeight = Math.abs(openPos - closePos);
                    
                    ctx.fillRect(
                        candleX,
                        candleTop,
                        candleWidth,
                        Math.max(candleHeight, 1)
                    );
                });
                
                ctx.restore();
                return false;
            }
        });
    }
    
    createPriceChart(canvasId, symbol, data) {
        const ctx = document.getElementById(canvasId).getContext('2d');
        
        const chart = new Chart(ctx, {
            type: 'candlestick',
            data: {
                datasets: [{
                    label: symbol,
                    data: this.formatChartData(data),
                    color: {
                        up: '#10b981',
                        down: '#ef4444',
                        unchanged: '#64748b'
                    }
                }]
            },
            options: this.getPriceChartOptions(symbol)
        });
        
        this.charts.set(canvasId, chart);
        return chart;
    }
    
    createLineChart(canvasId, label, data, color = '#3b82f6') {
        const ctx = document.getElementById(canvasId).getContext('2d');
        
        const chart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: data.labels,
                datasets: [{
                    label: label,
                    data: data.values,
                    borderColor: color,
                    backgroundColor: this.hexToRgba(color, 0.1),
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4
                }]
            },
            options: this.getLineChartOptions()
        });
        
        this.charts.set(canvasId, chart);
        return chart;
    }
    
    createBarChart(canvasId, label, data, color = '#3b82f6') {
        const ctx = document.getElementById(canvasId).getContext('2d');
        
        const chart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: data.labels,
                datasets: [{
                    label: label,
                    data: data.values,
                    backgroundColor: this.hexToRgba(color, 0.7),
                    borderColor: color,
                    borderWidth: 1
                }]
            },
            options: this.getBarChartOptions()
        });
        
        this.charts.set(canvasId, chart);
        return chart;
    }
    
    createPieChart(canvasId, data) {
        const ctx = document.getElementById(canvasId).getContext('2d');
        
        const chart = new Chart(ctx, {
            type: 'pie',
            data: {
                labels: data.labels,
                datasets: [{
                    data: data.values,
                    backgroundColor: [
                        '#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
                        '#ec4899', '#06b6d4', '#84cc16', '#f97316', '#6366f1'
                    ],
                    borderWidth: 1,
                    borderColor: this.theme === 'dark' ? '#334155' : '#e2e8f0'
                }]
            },
            options: this.getPieChartOptions()
        });
        
        this.charts.set(canvasId, chart);
        return chart;
    }
    
    formatChartData(rawData) {
        return rawData.map(item => ({
            x: new Date(item.timestamp),
            o: item.open,
            h: item.high,
            l: item.low,
            c: item.close
        }));
    }
    
    getPriceChartOptions(symbol) {
        const gridColor = this.theme === 'dark' ? '#334155' : '#e2e8f0';
        const textColor = this.theme === 'dark' ? '#cbd5e1' : '#64748b';
        
        return {
            responsive: true,
            maintainAspectRatio: false,
            animation: {
                duration: 0 // Disable animation for real-time updates
            },
            scales: {
                x: {
                    type: 'time',
                    time: {
                        unit: 'hour',
                        displayFormats: {
                            hour: 'MMM d, HH:mm',
                            day: 'MMM d'
                        }
                    },
                    grid: {
                        color: gridColor,
                        drawBorder: false
                    },
                    ticks: {
                        color: textColor,
                        maxRotation: 0
                    }
                },
                y: {
                    position: 'right',
                    grid: {
                        color: gridColor,
                        drawBorder: false
                    },
                    ticks: {
                        color: textColor,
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
                    mode: 'index',
                    intersect: false,
                    backgroundColor: this.theme === 'dark' ? '#1e293b' : '#ffffff',
                    titleColor: textColor,
                    bodyColor: textColor,
                    borderColor: gridColor,
                    borderWidth: 1,
                    callbacks: {
                        title: function(tooltipItems) {
                            const date = new Date(tooltipItems[0].parsed.x);
                            return date.toLocaleString();
                        },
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
                },
                crosshair: {
                    line: {
                        color: '#3b82f6',
                        width: 1,
                        dashPattern: [5, 5]
                    },
                    sync: {
                        enabled: false
                    },
                    zoom: {
                        enabled: false
                    }
                }
            },
            interaction: {
                intersect: false,
                mode: 'index'
            }
        };
    }
    
    getLineChartOptions() {
        const gridColor = this.theme === 'dark' ? '#334155' : '#e2e8f0';
        const textColor = this.theme === 'dark' ? '#cbd5e1' : '#64748b';
        
        return {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: {
                        color: gridColor,
                        drawBorder: false
                    },
                    ticks: {
                        color: textColor
                    }
                },
                y: {
                    grid: {
                        color: gridColor,
                        drawBorder: false
                    },
                    ticks: {
                        color: textColor
                    }
                }
            },
            plugins: {
                legend: {
                    labels: {
                        color: textColor
                    }
                }
            }
        };
    }
    
    getBarChartOptions() {
        const gridColor = this.theme === 'dark' ? '#334155' : '#e2e8f0';
        const textColor = this.theme === 'dark' ? '#cbd5e1' : '#64748b';
        
        return {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    grid: {
                        color: gridColor,
                        drawBorder: false
                    },
                    ticks: {
                        color: textColor
                    }
                },
                y: {
                    beginAtZero: true,
                    grid: {
                        color: gridColor,
                        drawBorder: false
                    },
                    ticks: {
                        color: textColor
                    }
                }
            },
            plugins: {
                legend: {
                    labels: {
                        color: textColor
                    }
                }
            }
        };
    }
    
    getPieChartOptions() {
        const textColor = this.theme === 'dark' ? '#cbd5e1' : '#64748b';
        
        return {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'right',
                    labels: {
                        color: textColor,
                        padding: 20
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const label = context.label || '';
                            const value = context.parsed;
                            const total = context.dataset.data.reduce((a, b) => a + b, 0);
                            const percentage = Math.round((value / total) * 100);
                            return `${label}: ${value} (${percentage}%)`;
                        }
                    }
                }
            }
        };
    }
    
    updateChartData(chartId, newData, datasetIndex = 0) {
        const chart = this.charts.get(chartId);
        if (chart) {
            chart.data.datasets[datasetIndex].data = newData;
            chart.update();
        }
    }
    
    addChartData(chartId, newPoint, datasetIndex = 0) {
        const chart = this.charts.get(chartId);
        if (chart) {
            chart.data.datasets[datasetIndex].data.push(newPoint);
            
            // Remove oldest point if we have too many
            if (chart.data.datasets[datasetIndex].data.length > 100) {
                chart.data.datasets[datasetIndex].data.shift();
            }
            
            chart.update();
        }
    }
    
    updateChartTheme(chartId) {
        const chart = this.charts.get(chartId);
        if (chart) {
            const options = chart.options;
            const gridColor = this.theme === 'dark' ? '#334155' : '#e2e8f0';
            const textColor = this.theme === 'dark' ? '#cbd5e1' : '#64748b';
            
            // Update scales
            if (options.scales) {
                Object.values(options.scales).forEach(scale => {
                    if (scale.grid) scale.grid.color = gridColor;
                    if (scale.ticks) scale.ticks.color = textColor;
                });
            }
            
            // Update plugins
            if (options.plugins) {
                if (options.plugins.legend && options.plugins.legend.labels) {
                    options.plugins.legend.labels.color = textColor;
                }
                if (options.plugins.tooltip) {
                    options.plugins.tooltip.backgroundColor = this.theme === 'dark' ? '#1e293b' : '#ffffff';
                    options.plugins.tooltip.titleColor = textColor;
                    options.plugins.tooltip.bodyColor = textColor;
                    options.plugins.tooltip.borderColor = gridColor;
                }
            }
            
            chart.update();
        }
    }
    
    updateAllChartsTheme() {
        this.charts.forEach((chart, chartId) => {
            this.updateChartTheme(chartId);
        });
    }
    
    destroyChart(chartId) {
        const chart = this.charts.get(chartId);
        if (chart) {
            chart.destroy();
            this.charts.delete(chartId);
        }
    }
    
    hexToRgba(hex, alpha = 1) {
        const r = parseInt(hex.slice(1, 3), 16);
        const g = parseInt(hex.slice(3, 5), 16);
        const b = parseInt(hex.slice(5, 7), 16);
        
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    
    // Utility functions for common chart operations
    static calculateSMA(data, period) {
        const sma = [];
        for (let i = period - 1; i < data.length; i++) {
            const sum = data.slice(i - period + 1, i + 1).reduce((a, b) => a + b, 0);
            sma.push(sum / period);
        }
        return sma;
    }
    
    static calculateEMA(data, period) {
        const k = 2 / (period + 1);
        const ema = [data[0]];
        
        for (let i = 1; i < data.length; i++) {
            ema.push(data[i] * k + ema[i - 1] * (1 - k));
        }
        
        return ema;
    }
    
    static calculateRSI(data, period = 14) {
        const gains = [];
        const losses = [];
        
        for (let i = 1; i < data.length; i++) {
            const change = data[i] - data[i - 1];
            gains.push(Math.max(change, 0));
            losses.push(Math.max(-change, 0));
        }
        
        let avgGain = gains.slice(0, period).reduce((a, b) => a + b, 0) / period;
        let avgLoss = losses.slice(0, period).reduce((a, b) => a + b, 0) / period;
        
        const rsi = [100 - (100 / (1 + avgGain / avgLoss))];
        
        for (let i = period; i < gains.length; i++) {
            avgGain = (avgGain * (period - 1) + gains[i]) / period;
            avgLoss = (avgLoss * (period - 1) + losses[i]) / period;
            const rs = avgGain / avgLoss;
            rsi.push(100 - (100 / (1 + rs)));
        }
        
        return rsi;
    }
    
    static calculateMACD(data, fastPeriod = 12, slowPeriod = 26, signalPeriod = 9) {
        const fastEMA = this.calculateEMA(data, fastPeriod);
        const slowEMA = this.calculateEMA(data, slowPeriod);
        
        const macdLine = fastEMA.map((value, index) => value - slowEMA[index]);
        const signalLine = this.calculateEMA(macdLine, signalPeriod);
        const histogram = macdLine.map((value, index) => value - signalLine[index]);
        
        return {
            macdLine: macdLine.slice(slowPeriod - 1),
            signalLine: signalLine.slice(slowPeriod - 1),
            histogram: histogram.slice(slowPeriod - 1)
        };
    }
}

// Initialize charts
document.addEventListener('DOMContentLoaded', () => {
    window.tradingCharts = new TradingCharts();
    window.tradingCharts.init();
});

// Export utility functions
window.TradingCharts = TradingCharts;
