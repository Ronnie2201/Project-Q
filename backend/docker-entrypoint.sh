#!/bin/bash

set -e

# Wait for database
if [ -n "$DATABASE_URL" ]; then
    echo "Waiting for database..."
    while ! nc -z $(echo $DATABASE_URL | sed -e 's/.*@//' -e 's/\/.*//' | cut -d: -f1) \
                 $(echo $DATABASE_URL | sed -e 's/.*@//' -e 's/\/.*//' | cut -d: -f2); do
        sleep 2
    done
    echo "Database is ready!"
fi

# Wait for Redis
if [ -n "$REDIS_URL" ]; then
    echo "Waiting for Redis..."
    while ! nc -z $(echo $REDIS_URL | sed -e 's/redis:\/\///' | cut -d: -f1) \
                 $(echo $REDIS_URL | sed -e 's/redis:\/\///' | cut -d: -f2); do
        sleep 2
    done
    echo "Redis is ready!"
fi

# Run database migrations
if [ "$RUN_MIGRATIONS" = "true" ]; then
    echo "Running database migrations..."
    alembic upgrade head
fi

# Initialize database if needed
if [ "$INIT_DB" = "true" ]; then
    echo "Initializing database..."
    python scripts/init-db.py
fi

# Start services based on environment
if [ "$ENVIRONMENT" = "production" ]; then
    # Start all services in production
    echo "Starting production services..."
    
    # Start Celery worker in background
    celery -A celery_app worker --loglevel=info --logfile=/app/logs/celery.log &
    
    # Start Celery beat in background
    celery -A celery_app beat --loglevel=info --logfile=/app/logs/celerybeat.log &
    
    # Start Flower monitoring in background
    celery -A celery_app flower --port=5555 --logfile=/app/logs/flower.log &
    
    # Start main application
    exec uvicorn main:app \
        --host 0.0.0.0 \
        --port 8000 \
        --workers 4 \
        --log-level info \
        --access-log
    
else
    # Development mode
    echo "Starting development server..."
    
    # Start Celery worker
    celery -A celery_app worker --loglevel=info &
    
    # Start main application with auto-reload
    exec uvicorn main:app \
        --host 0.0.0.0 \
        --port 8000 \
        --reload \
        --reload-dir /app \
        --log-level debug
fi
