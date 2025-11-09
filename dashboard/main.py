import sys
import threading
import queue
import subprocess
import signal
import os
import logging
from PyQt5 import QtWidgets, QtCore

from dashboard.webhook.subprocess_manager import WebhookSubprocessManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("dashboard")

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, event_queue: queue.Queue):
        super().__init__()
        self.event_queue = event_queue
        self.init_ui()
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.process_events)
        self.timer.start(100)

    def init_ui(self):
        self.setWindowTitle("Project-X Dashboard")
        self.resize(800, 600)

        self.label = QtWidgets.QLabel("Events will be displayed here", self)
        self.label.setGeometry(20, 20, 760, 40)

        self.log = QtWidgets.QTextEdit(self)
        self.log.setReadOnly(True)
        self.log.setGeometry(20, 80, 760, 480)

    def process_events(self):
        while not self.event_queue.empty():
            event = self.event_queue.get()
            self.log.append(f"Received event: {event}")

def main():
    # Thread-safe queue for webhook events
    event_queue = queue.Queue()

    # Start webhook subprocess manager
    webhook_manager = WebhookSubprocessManager(event_queue)
    webhook_manager.start()

    app = QtWidgets.QApplication(sys.argv)
    main_window = MainWindow(event_queue)
    main_window.show()

    def signal_handler(sig, frame):
        logger.info("Shutting down dashboard and webhook subprocess")
        webhook_manager.stop()
        app.quit()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    exit_code = app.exec_()
    webhook_manager.stop()
    sys.exit(exit_code)

if __name__ == "__main__":
    main()
