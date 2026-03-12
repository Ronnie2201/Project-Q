# MLflow Tracking Server Dockerfile
FROM python:3.9-slim

LABEL maintainer="ML Pipeline Team"
LABEL version="1.0"
LABEL description="MLflow Tracking Server with PostgreSQL backend"

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    postgresql-client \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    MLFLOW_PORT=5000 \
    MLFLOW_HOST=0.0.0.0

# Create non-root user
RUN useradd -m -u 1000 mlflow && \
    mkdir -p /mlflow && \
    chown -R mlflow:mlflow /mlflow

# Set working directory
WORKDIR /mlflow

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy entrypoint script
COPY docker-entrypoint.sh .
RUN chmod +x docker-entrypoint.sh

# Copy MLflow server script
COPY mlflow_server.py .

# Create directories for artifacts
RUN mkdir -p /mlflow/artifacts /mlflow/logs && \
    chown -R mlflow:mlflow /mlflow/artifacts /mlflow/logs

# Switch to non-root user
USER mlflow

# Expose MLflow port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

# Set entrypoint
ENTRYPOINT ["./docker-entrypoint.sh"]

# Default command
CMD ["python", "mlflow_server.py"]
