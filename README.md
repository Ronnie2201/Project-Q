# Project-X

## Project Description

Project-X is a modular, production-grade trading platform integrating real-time market data collection, machine learning-powered prediction services, algorithmic trading strategies, risk management, and a rich user interface dashboard. It utilizes modern microservices architecture, containerization, and Kubernetes orchestration to ensure scalability, observability, and maintainability.

### Key Features

- **Dashboard**: PyQt5 desktop GUI with embedded Flask webhook for real-time event visualization.
- **API Connection**: FastAPI observability microservice with Prometheus metrics and OpenTelemetry tracing.
- **Backend**: FastAPI ML prediction service with robust model registry management.
- **Trainmodel**: Streamlit training studio supporting data upload, preprocessing, model training, and SHAP explainability.
- **Core Trading Engine**: Modular Python scripts implementing data collection, prediction consumption, trading strategies, order execution, and risk management.
- **CI/CD Pipeline**: Automated linting, testing, building, and deployment with GitHub Actions.
- **Monitoring & Alerting**: Prometheus, Grafana dashboards, and Alertmanager integrations.
- **Containerized Deployment**: Docker and Kubernetes Helm charts for multi-service orchestration.

## Architecture Overview

