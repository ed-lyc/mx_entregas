# Entorno de análisis de datos: Jupyter Lab + stack de DS + cliente MLflow.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GIT_PYTHON_REFRESH=quiet

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# El código (notebooks/, src/) se monta como volumen desde docker-compose.
