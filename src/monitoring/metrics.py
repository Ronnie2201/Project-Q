from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry
from typing import Dict, Any

registry = CollectorRegistry()

orders_submitted_total = Counter("orders_submitted_total", "Total orders submitted", registry=registry)
orders_filled_total = Counter("orders_filled_total", "Total orders filled", registry=registry)
strategies_active_gauge = Gauge("strategies_active", "Active strategies", registry=registry)
model_latency_histogram = Histogram("model_latency_seconds", "Model serving latency", registry=registry)
data_quality_score_gauge = Gauge("data_quality_score", "Data quality per asset", ["asset"], registry=registry)


def collect_metrics():
    return registry


# for demo alerts
def get_active_alerts():
    return [{"severity": "info", "msg": "All systems nominal"}]
