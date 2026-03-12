import subprocess
import sys
import threading
import queue
import time
import logging
import os
import signal
import socket
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("webhook_manager")

class WebhookSubprocessManager:
    def __init__(self, event_queue: queue.Queue):
        self.event_queue = event_queue
        self.process = None
        self.thread = None
        self._stop_event = threading.Event()
        self.webhook_port = int(os.getenv('FLASK_WEBHOOK_PORT', 5000))
        self.poll_interval = 0.5

    def start(self):
        if self.process is not None:
            logger.warning("Webhook subprocess already running")
            return

        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), 'app.py')]
        env = os.environ.copy()
        env['FLASK_WEBHOOK_PORT'] = str(self.webhook_port)

        logger.info("Starting webhook subprocess")
        self.process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        self.thread = threading.Thread(target=self._poll_webhook_events, daemon=True)
        self.thread.start()

    def _poll_webhook_events(self):
        # Since webhook events are pushed to the queue from Flask app,
        # here we just check if process is alive and handle restarts if needed.
        while not self._stop_event.is_set():
            if self.process.poll() is not None:
                logger.error("Webhook subprocess terminated unexpectedly. Restarting...")
                self.start()
            time.sleep(self.poll_interval)

    def stop(self):
        self._stop_event.set()
        if self.process:
            logger.info("Stopping webhook subprocess")
            try:
                if self.process.poll() is None:
                    if os.name == 'nt':
                        self.process.terminate()
                    else:
                        self.process.send_signal(signal.SIGINT)
                    self.process.wait(timeout=5)
            except Exception as e:
                logger.error(f"Error stopping webhook subprocess: {e}")
            self.process = None
        if self.thread:
            self.thread.join(timeout=1)
            self.thread = None
