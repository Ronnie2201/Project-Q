from scripts.execution import ExecutionEngine
import os

def main():
    api_key = os.getenv("TRADING_API_KEY", "")
    api_secret = os.getenv("TRADING_API_SECRET", "")
    executor = ExecutionEngine(api_key, api_secret)
    success = executor.execute_trade("AAPL", 10, "buy")
    if success:
        print("Trade executed successfully")
    else:
        print("Trade execution failed")

if __name__ == "__main__":
    main()
