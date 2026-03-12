"""
Data pipeline for fetching, processing, and storing trading data
"""
import asyncio
import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
import aiohttp
import ccxt
import structlog

from config import config
from schemas import TradingDataSchema, MarketDataSchema
from utils import save_to_parquet, load_from_parquet, get_db_session

logger = structlog.get_logger(__name__)

class DataPipeline:
    """Pipeline for handling trading data"""
    
    def __init__(self):
        self.exchange = None
        self.session: Optional[aiohttp.ClientSession] = None
        
    async def initialize(self):
        """Initialize data pipeline"""
        try:
            # Initialize exchange connection
            if config.trading_data_source == "binance":
                exchange_class = ccxt.binance
            elif config.trading_data_source == "kucoin":
                exchange_class = ccxt.kucoin
            elif config.trading_data_source == "coinbase":
                exchange_class = ccxt.coinbase
            else:
                exchange_class = ccxt.binance  # Default
            
            self.exchange = exchange_class({
                'apiKey': config.trading_api_key,
                'secret': config.trading_api_secret,
                'enableRateLimit': True,
                'options': {
                    'defaultType': 'spot'
                }
            })
            
            # Initialize HTTP session
            self.session = aiohttp.ClientSession()
            
            logger.info("Data pipeline initialized", source=config.trading_data_source)
            
        except Exception as e:
            logger.error("Failed to initialize data pipeline", error=str(e))
            raise
    
    async def fetch_ohlcv_data(
        self,
        symbol: str,
        timeframe: str = '1h',
        limit: int = 1000,
        since: Optional[int] = None
    ) -> pd.DataFrame:
        """Fetch OHLCV data from exchange"""
        try:
            logger.info("Fetching OHLCV data", symbol=symbol, timeframe=timeframe)
            
            # Fetch data from exchange
            ohlcv = await asyncio.to_thread(
                self.exchange.fetch_ohlcv,
                symbol,
                timeframe,
                since=since,
                limit=limit
            )
            
            # Convert to DataFrame
            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            
            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Add symbol
            df['symbol'] = symbol
            
            logger.info("OHLCV data fetched", 
                       symbol=symbol, 
                       timeframe=timeframe,
                       rows=len(df),
                       date_range=f"{df.index.min()} to {df.index.max()}")
            
            return df
            
        except Exception as e:
            logger.error("Failed to fetch OHLCV data", 
                        symbol=symbol, 
                        timeframe=timeframe,
                        error=str(e))
            raise
    
    async def fetch_multiple_symbols(
        self,
        symbols: List[str],
        timeframe: str = '1h',
        days_back: int = 30
    ) -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple symbols"""
        try:
            results = {}
            
            # Calculate since timestamp
            since = int((datetime.now() - timedelta(days=days_back)).timestamp() * 1000)
            
            # Fetch data concurrently
            tasks = []
            for symbol in symbols:
                task = self.fetch_ohlcv_data(symbol, timeframe, since=since)
                tasks.append(task)
            
            data_frames = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results
            for symbol, df in zip(symbols, data_frames):
                if isinstance(df, Exception):
                    logger.error(f"Failed to fetch data for {symbol}", error=str(df))
                else:
                    results[symbol] = df
            
            logger.info("Multiple symbols data fetched", 
                       symbols_fetched=list(results.keys()),
                       total_symbols=len(symbols))
            
            return results
            
        except Exception as e:
            logger.error("Failed to fetch multiple symbols", error=str(e))
            raise
    
    async def fetch_order_book(
        self,
        symbol: str,
        limit: int = 20
    ) -> Dict[str, Any]:
        """Fetch order book data"""
        try:
            orderbook = await asyncio.to_thread(
                self.exchange.fetch_order_book,
                symbol,
                limit
            )
            
            return {
                'symbol': symbol,
                'timestamp': datetime.utcnow(),
                'bids': orderbook['bids'],
                'asks': orderbook['asks'],
                'bid_volume': sum(bid[1] for bid in orderbook['bids']),
                'ask_volume': sum(ask[1] for ask in orderbook['asks'])
            }
            
        except Exception as e:
            logger.error("Failed to fetch order book", symbol=symbol, error=str(e))
            raise
    
    async def fetch_ticker_data(self, symbol: str) -> Dict[str, Any]:
        """Fetch ticker data"""
        try:
            ticker = await asyncio.to_thread(self.exchange.fetch_ticker, symbol)
            
            return {
                'symbol': symbol,
                'timestamp': datetime.utcnow(),
                'last_price': ticker['last'],
                'bid': ticker['bid'],
                'ask': ticker['ask'],
                'volume': ticker['quoteVolume'],
                'change_24h': ticker['percentage'],
                'high_24h': ticker['high'],
                'low_24h': ticker['low']
            }
            
        except Exception as e:
            logger.error("Failed to fetch ticker", symbol=symbol, error=str(e))
            raise
    
    def calculate_returns(self, df: pd.DataFrame, periods: List[int] = [1, 5, 10, 20]) -> pd.DataFrame:
        """Calculate returns for different periods"""
        try:
            for period in periods:
                df[f'returns_{period}'] = df['close'].pct_change(period)
            
            return df
            
        except Exception as e:
            logger.error("Failed to calculate returns", error=str(e))
            raise
    
    def calculate_volatility(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Calculate rolling volatility"""
        try:
            df['volatility'] = df['returns_1'].rolling(window=window).std() * np.sqrt(252)
            return df
            
        except Exception as e:
            logger.error("Failed to calculate volatility", error=str(e))
            raise
    
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators"""
        try:
            # Moving averages
            for window in [5, 10, 20, 50, 100]:
                df[f'sma_{window}'] = df['close'].rolling(window=window).mean()
                df[f'ema_{window}'] = df['close'].ewm(span=window, adjust=False).mean()
            
            # Bollinger Bands
            df['bb_middle'] = df['close'].rolling(window=20).mean()
            bb_std = df['close'].rolling(window=20).std()
            df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
            df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
            
            # RSI
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # MACD
            exp1 = df['close'].ewm(span=12, adjust=False).mean()
            exp2 = df['close'].ewm(span=26, adjust=False).mean()
            df['macd'] = exp1 - exp2
            df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
            df['macd_histogram'] = df['macd'] - df['macd_signal']
            
            # Volume indicators
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            
            logger.info("Technical indicators calculated", indicators_count=len(df.columns))
            
            return df
            
        except Exception as e:
            logger.error("Failed to calculate technical indicators", error=str(e))
            raise
    
    async def save_to_database(self, data: pd.DataFrame, table_name: str = 'market_data'):
        """Save data to database"""
        try:
            async with get_db_session() as session:
                # Convert DataFrame to list of dictionaries
                records = data.reset_index().to_dict('records')
                
                # Create and insert records
                for record in records:
                    market_data = MarketDataSchema(**record)
                    session.add(market_data)
                
                await session.commit()
                
                logger.info("Data saved to database", 
                           table=table_name, 
                           records=len(records))
                
        except Exception as e:
            logger.error("Failed to save to database", error=str(e))
            raise
    
    async def load_training_data(
        self,
        symbol: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """Load training data for a symbol"""
        try:
            # Try to load from database first
            async with get_db_session() as session:
                query = f"""
                    SELECT * FROM market_data 
                    WHERE symbol = :symbol 
                    AND timestamp BETWEEN :start_date AND :end_date
                    ORDER BY timestamp
                """
                
                result = await session.execute(
                    query,
                    {
                        'symbol': symbol,
                        'start_date': start_date or datetime(2020, 1, 1),
                        'end_date': end_date or datetime.now()
                    }
                )
                
                rows = result.fetchall()
                
                if rows:
                    df = pd.DataFrame([dict(row) for row in rows])
                    df.set_index('timestamp', inplace=True)
                    logger.info("Data loaded from database", symbol=symbol, rows=len(df))
                    return df
            
            # If no data in database, fetch from exchange
            logger.info("No data in database, fetching from exchange", symbol=symbol)
            df = await self.fetch_ohlcv_data(symbol, timeframe='1h', limit=5000)
            
            # Process the data
            df = self.calculate_returns(df)
            df = self.calculate_volatility(df)
            df = self.calculate_technical_indicators(df)
            
            # Save to database for future use
            await self.save_to_database(df)
            
            return df
            
        except Exception as e:
            logger.error("Failed to load training data", symbol=symbol, error=str(e))
            raise
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.session:
            await self.session.close()
        
        if self.exchange:
            await asyncio.to_thread(self.exchange.close)
        
        logger.info("Data pipeline cleaned up")
