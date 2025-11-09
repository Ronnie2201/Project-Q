import os
import logging
from typing import List, Optional
from scripts.data_collector import MarketDataCollector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("core_trading_engine.data_collection")

DATABASE_URI = os.getenv('DATABASE_URI', 'sqlite:///data/trading.db')
API_KEY = os.getenv('MARKET_DATA_API_KEY')

class DataCollectorWrapper:
    def __init__(self, symbols: List[str]):
        self.collector = MarketDataCollector(db_uri=DATABASE_URI, api_key=API_KEY)
        self.symbols = symbols

    def collect_realtime(self, interval_sec: int = 60):
        self.collector.run_real_time(self.symbols, interval_sec)

    def collect_batch(self):
        self.collector.collect_batch(self.symbols)
