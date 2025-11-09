import os
import time
import logging
from typing import Dict, Optional

import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("execution")

BROKER_API_KEY = os.getenv('BROKER_API_KEY')
BROKER_API_URL = os.getenv('BROKER_API_URL', 'https://api.broker.example.com/orders')

class OrderExecutor:
    def __init__(self, api_key: str = BROKER_API_KEY, api_url: str = BROKER_API_URL):
        if not api_key:
            raise ValueError("BROKER_API_KEY environment variable is required")
        self.api_key = api_key
        self.api_url = api_url
        self.session = requests.Session()
        self.session.headers.update({'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'})

    def submit_order(self, symbol: str, side: str, quantity: float, price: Optional[float] = None, order_type: str = 'market') -> Optional[Dict]:
        """
        Submit an order to the broker API.

        Args:
            symbol: Trading symbol
            side: 'buy' or 'sell'
            quantity: number of units
            price: Limit price if order_type is 'limit', ignored otherwise
            order_type: 'market' or 'limit'

        Returns:
            Order confirmation dict or None if failed
        """
        try:
            payload = {
                'symbol': symbol,
                'side': side,
                'quantity': quantity,
                'type': order_type
            }
            if order_type == 'limit' and price is not None:
                payload['price'] = price

            logger.info(f"Submitting {order_type} order: {payload}")
            response = self.session.post(self.api_url, json=payload, timeout=10)
            response.raise_for_status()
            order_response = response.json()
            logger.info(f"Order submitted successfully: {order_response}")
            return order_response
        except requests.RequestException as e:
            logger.error(f"Order submission failed: {e}")
            return None

    def check_order_status(self, order_id: str) -> Optional[str]:
        """
        Check the order status from broker API.

        Args:
            order_id: Broker order identifier

        Returns:
            Order status string or None if failed
        """
        try:
            url = f"{self.api_url}/{order_id}"
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            status = response.json().get('status')
            logger.info(f"Order {order_id} status: {status}")
            return status
        except requests.RequestException as e:
            logger.error(f"Failed to fetch order status for {order_id}: {e}")
            return None

if __name__ == "__main__":
    # Example standalone usage
    executor = OrderExecutor()
    order = executor.submit_order(symbol='AAPL', side='buy', quantity=10)
    if order:
        order_id = order.get('id')
        if order_id:
            time.sleep(5)
            status = executor.check_order_status(order_id)
            print(f"Order status: {status}")
