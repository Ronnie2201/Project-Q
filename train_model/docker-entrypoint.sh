#!/bin/bash

# Activate virtual environment if needed
# source venv/bin/activate

# Set Python path
export PYTHONPATH=/app:$PYTHONPATH

# Create directories if they don't exist
mkdir -p /app/data/raw /app/data/processed /app/data/features /app/data/models /app/logs

# Wait for dependencies if needed
# while ! nc -z redis 6379; do
#   echo "Waiting for Redis..."
#   sleep 2
# done

# while ! nc -z postgres 5432; do
#   echo "Waiting for PostgreSQL..."
#   sleep 2
# done

# Run database migrations if needed
# alembic upgrade head

# Start the appropriate service based on environment
if [ "$SERVICE_TYPE" = "training" ]; then
    echo "Starting training service..."
    python scripts/train_model.py
    
elif [ "$SERVICE_TYPE" = "serving" ]; then
    echo "Starting model serving service..."
    python main.py
    
elif [ "$SERVICE_TYPE" = "mlflow" ]; then
    echo "Starting MLFlow server..."
    python mlflow/mlflow_server.py
    
else
    echo "Starting development server..."
    python main.py
fi
