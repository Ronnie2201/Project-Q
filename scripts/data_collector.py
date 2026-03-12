import os
import time
import logging
from typing import Optional
import requests
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("data_collector")

class MarketDataCollector:
    def __init__(self, api_url: str, storage_path: str):
        if not api_url:
            raise ValueError("API URL must not be empty")
        if not storage_path:
            raise ValueError("Storage path must not be empty")
        self.api_url = api_url
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)

    def fetch_data(self, symbol: str, interval: str = "1m") -> Optional[pd.DataFrame]:
        try:
            params = {"symbol": symbol, "interval": interval}
            response = requests.get(self.api_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            df = pd.DataFrame(data)
            logger.info(f"Fetched {len(df)} records for symbol {symbol}")
            return df
        except requests.RequestException as e:
            logger.error(f"Error fetching data: {e}")
            return None

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            logger.warning("Empty dataframe received for preprocessing")
            return pd.DataFrame()
        df_clean = df.dropna()
        df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'], errors='coerce')
        df_clean = df_clean.dropna(subset=['timestamp'])
        df_clean = df_clean.sort_values('timestamp').reset_index(drop=True)
        logger.info(f"Preprocessed data with {len(df_clean)} records after cleaning")
        return df_clean

    def save_data(self, df: pd.DataFrame, filename: str) -> None:
        if df.empty:
            logger.warning("Empty dataframe, skipping save")
            return
        filepath = os.path.join(self.storage_path, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved data to {filepath}")

def main():
    api_url = os.getenv("MARKET_DATA_API_URL", "https://api.example.com/marketdata")
    storage_path = os.getenv("MARKET_DATA_STORAGE", "/data/market")
    symbols = os.getenv("MARKET_DATA_SYMBOLS", "AAPL,GOOG,MSFT").split(',')
    collector = MarketDataCollector(api_url, storage_path)
    interval = "1m"

    while True:
        for symbol in symbols:
            df = collector.fetch_data(symbol.strip(), interval=interval)
            df_clean = collector.preprocess_data(df)
            if not df_clean.empty:
                filename = f"{symbol.strip()}_{int(time.time())}.csv"
                collector.save_data(df_clean, filename)
        logger.info("Sleeping for 60 seconds before next fetch cycle")
        time.sleep(60)

if __name__ == "__main__":
    main()
