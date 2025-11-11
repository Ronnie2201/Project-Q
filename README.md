# Trading Platform - Prototype Implementation

This repository contains a runnable prototype of a trading platform architecture as described. It implements a simplified but functional system with core components:
- FastAPI HTTP API with endpoints for data, alpha, strategy, execution, risk, and monitoring.
- In-memory and simulated implementations for connectors, model registry, and broker adapter for paper trading.
- Background scheduler and a simulated real-time feed.
- Simple training and XAI stubs integrating with a mock registry.
- Basic backtesting engine and strategy orchestrator with a sample mean reversion strategy.

Features:
- API endpoints under `/api/*` for all major subsystems.
- Health endpoint at `/api/health`.
- Background real-time feed simulation and scheduler tasks.
- Simulated broker for paper trading and order routing.
- Simple in-memory model registry and training pipeline.
- Prometheus metrics exposition at `/api/monitoring/metrics`.

Prerequisites:
- Docker and Docker Compose (for containerized local run) OR Python 3.11+ and pip for local run.
- Recommended: at least 4GB RAM and network access for optional dependencies.

Installation (Local, without Docker):
1. Copy env.example to `.env` and fill required values:
    cp env.example .env
    # Edit .env as needed

2. Create virtual environment and install dependencies:
    python -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt

3. Run the application:
    uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

4. Visit:
    - Health: http://localhost:8000/api/health
    - Swagger UI: http://localhost:8000/docs

Using Docker Compose:
1. Copy env.example to `.env` and customize as needed.
2. Start services:
    docker-compose up --build

3. The app will be available at http://localhost:8000

Configuration:
- Environment variables are loaded from `.env` by default. See `env.example` for required keys.
- Default YAML config is in `src/config/defaults.yaml`.
- The config loader merges defaults and environment variables and validates required keys.

How to run tests:
- Install requirements (see above) and run:
    pytest -k "unit" -q

Project Structure:
- src/: Application code (API routers, data connectors, alpha, strategy, execution, risk, monitoring, utils)
- docker-compose.yml: Compose file for local development with Postgres, Redis, MLflow, Prometheus, Grafana.
- Dockerfile: Build instructions for containerizing the app.
- requirements.txt: All Python dependencies pinned.
- env.example: Environment variables template.

Troubleshooting:
- Missing config error on startup: ensure `.env` exists and contains the required keys from `env.example`.
- Port conflicts: ensure ports 8000, 6379, 5432, 5000, 9090, 3000 are free or change compose file.
- Slow startup with Docker: first build may take longer due to dependency installation.

Limitations & Notes:
- This is a simplified prototype built to be self-contained and runnable. Many production-grade features (secure secret management, full DB migrations, real connectors to exchanges/brokers, MLflow production integration, S3 artifact storage, real monitoring/alerting) are stubbed or simulated.
- The code follows the architecture described, but some modules are mock implementations for demonstration and local development purposes.

Contact / Support:
- For requests to extend the prototype (e.g., implement full MLflow integration, real exchange connectors, or production datastore integration), open an issue or request specific modules to be implemented.

License:
- MIT License (see LICENSE file)
