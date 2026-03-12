#!/bin/bash

# Wait for database if needed (uncomment if using database)
 while ! nc -z $DB_HOST $DB_PORT; do
   echo "Waiting for database..."
   sleep 2
 done

# Run database migrations (uncomment if using ORM)
# python -m flask db upgrade

# Start the application
if [ "$ENVIRONMENT" = "production" ]; then
    exec gunicorn \
        --bind 0.0.0.0:8080 \
        --workers 4 \
        --threads 2 \
        --timeout 120 \
        --access-logfile - \
        --error-logfile - \
        main:app
else
    exec python main.py
fi
