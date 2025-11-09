import logging
from flask import Flask, request, jsonify
import threading
import queue

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("webhook")

app = Flask(__name__)
event_queue = queue.Queue()

@app.route('/webhook', methods=['POST'])
def webhook():
    try:
        data = request.get_json(force=True)
        if not data:
            logger.warning("Empty payload received")
            return jsonify({'error': 'Empty payload'}), 400

        # Basic validation example
        if 'event_type' not in data or 'payload' not in data:
            logger.warning("Invalid payload structure")
            return jsonify({'error': 'Invalid payload structure'}), 400

        event_queue.put(data)
        logger.info(f"Received webhook event: {data['event_type']}")
        return jsonify({'status': 'success'}), 200
    except Exception as e:
        logger.error(f"Exception in webhook: {e}")
        return jsonify({'error': str(e)}), 500

def run_app(port: int = 5000):
    app.run(host='0.0.0.0', port=port, threaded=True)

if __name__ == "__main__":
    run_app()
