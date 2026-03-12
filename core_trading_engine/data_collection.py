import time
import logging
from scripts.data_collector import MarketDataCollector
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("core_trading_engine.data_collection")

def main():
    api_url = os.getenv("MARKET_DATA_API_URL", "https://api.example.com/marketdata")
    storage_path = os.getenv("MARKET_DATA_STORAGE", "./data/market")
    symbols = os.getenv("MARKET_DATA_SYMBOLS", "AAPL,GOOG,MSFT").split(',')

    collector = MarketDataCollector(api_url, storage_path)

    while True:
        for symbol in symbols:
            df = collector.fetch_data(symbol.strip())
            df_clean = collector.preprocess_data(df)
            if not df_clean.empty:
                filename = f"{symbol.strip()}_{int(time.time())}.csv"
                collector.save_data(df_clean, filename)
        logger.info("Completed data collection cycle, sleeping 60 seconds")
        time.sleep(60)

if __name__ == "__main__":
    main()
