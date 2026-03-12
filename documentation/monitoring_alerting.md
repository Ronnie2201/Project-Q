# Monitoring and Alerting Setup

## Prometheus

- Prometheus scrapes metrics from all microservices at configured intervals.
- Metrics endpoints exposed on `/metrics` for each service.
- Prometheus config located at `k8s/manifests/prometheus-config.yaml`.

## Grafana

- Pre-configured dashboards visualize trading metrics, ML model performance, and system health.
- Access Grafana UI at `http://<host>:3000`.
- Dashboards are imported from JSON files included in the repository.

## Alertmanager

- Alertmanager routes alerts triggered by Prometheus rules.
- Configured to send notifications via email and Slack.
- Config located at `k8s/manifests/alertmanager-config.yaml`.
- Critical alerts include:
  - Trading execution failures
  - Model prediction errors
  - System downtime

## OpenTelemetry

- Instrumentation enabled in API Connection and Backend services.
- Traces exported to OTLP collector endpoint.
- Trace data visualized in integrated tracing UI.

## Best Practices

- Ensure Prometheus scrape intervals match production environment load.
- Tune alert thresholds to minimize false positives.
- Regularly update dashboards to reflect evolving system metrics.
