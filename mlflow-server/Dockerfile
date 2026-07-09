# Servidor de tracking de MLflow compartido por todos los proyectos.
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1
RUN pip install --no-cache-dir mlflow==2.19.0

EXPOSE 5000
