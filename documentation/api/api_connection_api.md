# API Connection Observability API

## Endpoints

### `/metrics`

- **GET**
- Returns Prometheus metrics in text format.
- Used for scraping by Prometheus server.

### `/health`

- **GET**
- Returns JSON health status of the service.
- Example response:
