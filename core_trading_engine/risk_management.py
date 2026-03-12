from scripts.risk_management import RiskManager

def main():
    risk_manager = RiskManager(max_exposure=100000, stop_loss_pct=0.05)
    positions = {
        "AAPL": {"size": 50000, "entry_price": 150, "current_price": 140},
        "GOOG": {"size": 60000, "entry_price": 2700, "current_price": 2750},
    }
    risk_manager.enforce_limits(positions)

if __name__ == "__main__":
    main()
