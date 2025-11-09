# syntax=docker/dockerfile:1
FROM python:3.9-slim as builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip wheel --wheel-dir=/wheels -r requirements.txt

FROM python:3.9-slim as runtime

ENV FLASK_WEBHOOK_PORT=5000
ENV API_CONNECTION_HOST=0.0.0.0
ENV API_CONNECTION_PORT=8001
ENV BACKEND_HOST=0.0.0.0
ENV BACKEND_PORT=8002

WORKDIR /app

COPY --from=builder /wheels /wheels
RUN pip install --no-cache /wheels/*

COPY . .

EXPOSE ${FLASK_WEBHOOK_PORT} ${API_CONNECTION_PORT} ${BACKEND_PORT}

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8002"]
