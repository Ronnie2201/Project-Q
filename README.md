# Project-X

## Project Description

Project-X is a comprehensive modular trading platform integrating advanced machine learning, real-time data collection, and algorithmic trading capabilities. It features a PyQt5 dashboard with webhook integration, FastAPI microservices for observability and ML predictions, a Streamlit training studio for model development, and a core trading engine managing strategy execution, risk, and order placement.

## Features

- PyQt5 dashboard with embedded Flask webhook for event-driven UI updates
- FastAPI observability microservice with Prometheus metrics and OpenTelemetry tracing
- Backend FastAPI ML prediction service with robust model registry and versioning
- Streamlit-based training studio with preprocessing, model training, and SHAP explainability
- Core Trading Engine modules for data collection, prediction consumption, strategy formulation, execution, and risk management
- Docker and Kubernetes ready with Helm charts and monitoring stack (Prometheus, Grafana, Alertmanager)
- Comprehensive CI/CD with GitHub Actions, including linting, testing, and deployment
- Extensive testing coverage with pytest and integration tests

## Architecture Overview

- **Dashboard**: PyQt5 GUI launching a Flask webhook server subprocess; communicates via thread-safe queues.
- **API Connection**: FastAPI microservice exposing observability metrics and traces.
- **Backend**: FastAPI service providing ML model predictions.
- **Trainmodel**: Streamlit app for data preprocessing, model training, and evaluation.
- **Core Trading Engine**: Python modules orchestrating market data collection, predictions, trading strategy, order execution, and risk management.
- **Monitoring**: Prometheus scraping metrics, Grafana dashboards, Alertmanager for alerting, OpenTelemetry for traces.
- **Deployment**: Docker Compose for local multi-container development; Helm charts for Kubernetes production deployment.

## Prerequisites

- Python 3.9+
- Docker 20.10+
- Docker Compose 1.29+
- Kubernetes 1.20+ (for production deployment)
- Helm 3.6+
- Git

## Installation and Setup

1. **Clone the repository**

        git clone https://github.com/your-org/Project-X.git
        cd Project-X

2. **Create and activate Python virtual environment**

        python3 -m venv venv
        source venv/bin/activate

3. **Install Python dependencies**

        pip install -r requirements.txt

4. **Configure environment variables**

   Copy `.env.example` to `.env` and fill in the required values:

        cp .env.example .env

   Edit `.env` to specify ports, database URIs, API keys, ML model paths, etc.

5. **Run components locally**

   - **Dashboard**

         cd dashboard
         python main.py

   - **API Connection**

         cd api_connection
         uvicorn main:app --reload --host 0.0.0.0 --port 8001

   - **Backend**

         cd backend
         uvicorn main:app --reload --host 0.0.0.0 --port 8002

   - **Trainmodel**

         cd trainmodel
         streamlit run app.py

6. **Run with Docker Compose**

        docker-compose up --build

7. **Run tests**

        pytest tests/

## Configuration

- `.env` file holds all environment variables; see `.env.example` for details.
- Modify `docker-compose.yml` to adjust service ports, volumes, or environment.
- Kubernetes Helm charts located in `k8s/helm/`; use `helm install` for deployment.
- Prometheus and Grafana configs are in `k8s/manifests/` and `documentation/monitoring_alerting.md`.

## Usage Examples

- Use the Dashboard GUI to monitor strategy signals and real-time data.
- Access API Connection endpoints for observability metrics at `/metrics`.
- Submit prediction requests to Backend `/predict` endpoint.
- Train new ML models and evaluate them in Trainmodel Streamlit app.
- Core Trading Engine scripts can be imported or run standalone for algorithmic trading workflows.

## Troubleshooting

- Ensure all environment variables are correctly set in `.env`.
- Check logs for Docker containers using `docker-compose logs`.
- Validate API endpoints with `curl` or Postman.
- Use pytest verbose mode for detailed test failures.
- Confirm Kubernetes pods are healthy via `kubectl get pods`.

## Project Structure

    Project-X/
    ├── api_connection/          # FastAPI observability microservice
    ├── backend/                 # FastAPI ML prediction service
    ├── core_trading_engine/     # Trading engine modules
    ├── dashboard/               # PyQt5 dashboard and Flask webhook
    ├── documentation/           # API specs and monitoring docs
    ├── k8s/                     # Kubernetes manifests and Helm charts
    ├── scripts/                 # Utility scripts (data collector, predictor, etc)
    ├── trainmodel/              # Streamlit training studio
    ├── tests/                   # Pytest test cases
    ├── .env.example             # Environment variable template
    ├── .gitignore
    ├── CHANGELOG.md
    ├── CONTRIBUTING.md
    ├── Dockerfile
    ├── docker-compose.yml
    ├── LICENSE
    ├── README.md
    ├── requirements.txt
    └── workflows/               # GitHub Actions workflows

## Contribution

Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Documentation and Monitoring

- API specifications and usage located in `documentation/api/`
- Monitoring and alerting setup details in `documentation/monitoring_alerting.md`
- CI/CD pipeline defined in `.github/workflows/ci-cd.yml`

We welcome contributions, bug reports, and feature requests!

---

Thank you for using Project-X!
