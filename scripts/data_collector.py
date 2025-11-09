import os
import time
import logging
import requests
from datetime import datetime
from typing import Optional
from sqlalchemy import create_engine, Table, Column, Integer, Float, String, MetaData, DateTime
from sqlalchemy.exc import SQLAlchemyError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("data_collector")

DATABASE_URI = os.getenv('DATABASE_URI', 'sqlite:///data/trading.db')
MARKET_DATA_API_KEY = os.getenv('MARKET_DATA_API_KEY')

class MarketDataCollector:
    def __init__(self, db_uri: str = DATABASE_URI, api_key: Optional[str] = None):
        self.api_key = api_key
        self.engine = create_engine(db_uri, connect_args={"check_same_thread": False})
        self.metadata = MetaData()
        self.market_data = Table(
            'market_data', self.metadata,
            Column('id', Integer, primary_key=True, autoincrement=True),
            Column('symbol', String(20), nullable=False),
            Column('timestamp', DateTime, nullable=False),
            Column('price', Float, nullable=False),
            Column('volume', Float, nullable=True),
        )
        self.metadata.create_all(self.engine)

    def fetch_market_data(self, symbol: str) -> Optional[dict]:
        try:
            url = f'https://finnhub.io/api/v1/quote?symbol={symbol}&token={self.api_key}'
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            if 'c' in data and 't' in data:
                return {
                    'symbol': symbol,
                    'timestamp': datetime.fromtimestamp(data['t']),
                    'price': data['c'],
                    'volume': data.get('v', None)
                }
            logger.warning(f"Invalid data received for symbol {symbol}: {data}")
            return None
        except requests.RequestException as e:
            logger.error(f"Network error fetching market data for {symbol}: {e}")
            return None

    def save_market_data(self, data: dict) -> bool:
        try:
            with self.engine.connect() as conn:
                ins = self.market_data.insert().values(
                    symbol=data['symbol'],
                    timestamp=data['timestamp'],
                    price=data['price'],
                    volume=data['volume']
                )
                conn.execute(ins)
                conn.commit()
            logger.info(f"Saved market data for {data['symbol']} at {data['timestamp']}")
            return True
        except SQLAlchemyError as e:
            logger.error(f"Database error saving market data: {e}")
            return False

    def collect_batch(self, symbols: list) -> None:
        for symbol in symbols:
            data = self.fetch_market_data(symbol)
            if data:
                self.save_market_data(data)

    def run_real_time(self, symbols: list, interval_sec: int = 60) -> None:
        logger.info("Starting real-time data collection")
        try:
            while True:
                self.collect_batch(symbols)
                time.sleep(interval_sec)
        except KeyboardInterrupt:
            logger.info("Real-time data collection stopped by user")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Market Data Collector")
    parser.add_argument('--symbols', nargs='+', required=True, help='List of symbols to collect data for')
    parser.add_argument('--interval', type=int, default=60, help='Interval in seconds for real-time collection')
    parser.add_argument('--mode', choices=['batch', 'realtime'], default='batch', help='Collection mode')
    args = parser.parse_args()

    collector = MarketDataCollector(api_key=MARKET_DATA_API_KEY)

    if args.mode == 'batch':
        collector.collect_batch(args.symbols)
    else:
        collector.run_real_time(args.symbols, args.interval)
