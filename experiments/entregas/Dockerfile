# Imagen única del experimento entregas: entrenamiento (datos, EDA, ambos
# modelos) y serving de la API. Patrón basado en mlflow-server/Dockerfile.
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# graphviz: binario `dot` que necesita xgboost.plot_tree para arbol_decision.png.
RUN apt-get update \
    && apt-get install -y --no-install-recommends graphviz \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

COPY . .
